"""Measure the official ONNX Runtime wheel's Apple EPs using existing Hush graphs.

From the comparison working directory on the M5 Pro:
    python -B /path/to/apple_probe.py apple --graph graph --steps 12

Each combination gets a separate process. Timing covers graph invocation only.
EP assignment is observable in the ORT profile. A Core ML assignment alone
does not establish hardware use inside Core ML.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np
import onnxruntime as ort

from export_onnx import INPUTS, RESULTS, STEP_SHA256


COREML = "CoreMLExecutionProvider"
CPU = "CPUExecutionProvider"
XNN = "XnnpackExecutionProvider"
FIELDS = (("mask", 0, 32), ("coefs", 32, 672),
          ("convolution_history", 672, 992), ("gru", 992, 2272))


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create(path, ep, options, prefix=None):
    config = ort.SessionOptions()
    config.intra_op_num_threads = config.inter_op_num_threads = 1
    config.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    config.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    for pool in ("intra", "inter"):
        config.add_session_config_entry(f"session.{pool}_op.allow_spinning", "0")
    if prefix:
        config.enable_profiling = True
        config.profile_file_prefix = str(prefix)
        config.log_severity_level = 1
        if ep == COREML:
            options = dict(options, ProfileComputePlan="1")
    # Unsupported graph operators may be assigned to CPU. A failed provider
    # must never be silently replaced by a newly created CPU-only session.
    providers = [(ep, options), CPU] if ep != CPU else [CPU]
    session = ort.InferenceSession(str(path), config, providers=providers, enable_fallback=0)
    session.disable_fallback()
    expected = [ep, CPU] if ep != CPU else [CPU]
    if session.get_providers() != expected:
        raise RuntimeError(f"requested {expected}, got {session.get_providers()}")
    return session


def bind(session, dynamic, x, y):
    if dynamic:
        inp, out = {"packed": x.shape}, {"result": y.shape}
        rows = [(x, y)]
    else:
        inp, out = INPUTS, RESULTS
        rows = zip(x, y)
    bindings = []
    for a, b in rows:
        io = session.io_binding()
        for row, signature, attach in ((a, inp, io.bind_input), (b, out, io.bind_output)):
            offset = 0
            for name, shape in signature.items():
                attach(name, "cpu", 0, np.float32, shape, row.ctypes.data + 4*offset)
                offset += math.prod(shape)
            if offset != row.size:
                raise ValueError("invalid bound Hush tensor layout")
        bindings.append(io)

    def invoke():
        for io in bindings:
            session.run_with_iobinding(io)
    return invoke


def profile(session, dynamic, target):
    # One inference is enough to see the executing graph partitions. For the
    # fixed model, N-way service repeats the same single-stream graph N times.
    rng = np.random.default_rng(20261217)
    widths = [1, 8, 32] if dynamic else [1]
    for n in widths:
        x = rng.uniform(-.2, .2, (n, 1760)).astype(np.float32)
        y = np.empty((n, 2272), np.float32)
        bind(session, dynamic, x, y)()
        if not np.isfinite(y).all():
            raise ValueError("non-finite profiled output")
    raw = Path(session.end_profiling())
    events = json.loads(raw.read_bytes())
    kernels = Counter()
    executed = defaultdict(dict)
    records = []
    for event in events:
        a = event.get("args", {})
        name = event.get("name", "")
        if event.get("cat") != "Node" or not name.endswith("_kernel_time"):
            continue
        ep = a.get("provider", "unknown")
        idx = a.get("node_index", name)
        op = a.get("op_name", name)
        kernels[ep] += 1
        executed[ep][idx] = op
        records.append(dict(name=name, provider=ep, index=idx, op=op, us=event.get("dur")))
    if not kernels or "unknown" in kernels:
        raise ValueError("ORT node provider trace incomplete")
    with gzip.open(target, "wt") as out:
        json.dump(records, out, separators=(",", ":"))
    raw.unlink()
    return dict(profile_widths=widths, kernel_events=dict(kernels),
                executed_nodes={ep: len(ids) for ep, ids in executed.items()},
                operators={ep: dict(Counter(ids.values())) for ep, ids in executed.items()},
                trace=target.name)


def measure(session, oracle, dynamic, n, steps):
    # Distinct nonzero histories; propagate candidate and reference feedback
    # independently, so a low instantaneous error cannot hide drift.
    rng = np.random.default_rng(20261217+n)
    x = rng.uniform(-.25, .25, (n, 1760)).astype(np.float32)
    xref = x.copy()
    y = np.empty((n, 2272), np.float32)
    ref = np.empty_like(y)
    invoke = bind(session, dynamic, x, y)
    golden = bind(oracle, dynamic, xref, ref)
    features = rng.standard_normal((steps+3, n, 160)).astype(np.float32)
    expected = np.empty((steps+3, n, 2272), np.float32)
    for i, frame in enumerate(features):
        xref[:, :160] = frame
        golden()
        expected[i] = ref
        xref[:, 160:] = ref[:, 672:]
    errors = {k: 0. for k, _, _ in FIELDS}
    cpu, wall = [], []
    for i, frame in enumerate(features):
        x[:, :160] = frame
        before = time.process_time_ns()
        start = time.perf_counter_ns()
        invoke()
        elapsed = time.perf_counter_ns() - start
        used = time.process_time_ns() - before
        if i >= 3:
            cpu.append(used/1000)
            wall.append(elapsed/1000)
        diff = np.abs(expected[i]-y)
        if not np.isfinite(diff).all():
            raise ValueError("non-finite Hush output or reference")
        for name, lo, hi in FIELDS:
            errors[name] = max(errors[name], float(np.max(diff[:, lo:hi])))
        x[:, 160:] = y[:, 672:]
    passed = all(v <= (0 if k == "convolution_history" else 2e-4)
                 for k, v in errors.items())
    return dict(width=n, calls_per_step=1 if dynamic else n, steps=steps, warmup=3,
                max_abs_error=errors, accuracy_pass=passed, wall_us=wall, cpu_us=cpu,
                median_wall_us=statistics.median(wall), median_cpu_us=statistics.median(cpu))


def worker(row, graph, out, steps):
    ep = row["requested"]
    dynamic = row["graph"] == "hush-batched.onnx"
    path = graph / row["graph"]
    opts = {}
    if ep == COREML:
        opts = dict(ModelFormat=row["format"], MLComputeUnits=row["units"],
                    AllowLowPrecisionAccumulationOnGPU="0")
    elif ep == XNN:
        opts = dict(intra_op_num_threads="1")
    row["options"] = opts
    phase = "profile_init"
    try:
        session = create(path, ep, opts, out / row["id"])
        row["providers"] = session.get_providers()
        phase = "profile_run"
        row["profile"] = profile(session, dynamic, out / (row["id"]+".nodes.json.gz"))
        del session
        row["assigned"] = row["profile"]["executed_nodes"].get(ep, 0) > 0
        phase = "measurement_init"
        session = create(path, ep, opts)
        oracle = create(path, CPU, {})
        row["timings"] = []
        for n in (1, 8, 32):
            phase = f"width_{n}"
            row["timings"].append(measure(session, oracle, dynamic, n, steps))
        row["accuracy_pass"] = all(t["accuracy_pass"] for t in row["timings"])
        row["status"] = ("unassigned" if not row["assigned"] else
                         "ok" if row["accuracy_pass"] else "accuracy_failed")
    except Exception as exc:
        row.update(status="failed", phase=phase, error=str(exc)[:1800])
    save(out / (row["id"]+".json"), row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--graph", type=Path, default=Path("graph"))
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(json.loads(args.worker), args.graph, args.out, args.steps)
        return
    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    if chip != "Apple M5 Pro" or platform.machine() != "arm64" or ort.__version__ != "1.32.0":
        raise ValueError("expected native Apple M5 Pro and ONNX Runtime 1.32.0")
    if args.steps < 1:
        parser.error("steps must be positive")
    hashes = {name: digest(args.graph / name) for name in ("hush-step.onnx", "hush-batched.onnx")}
    batch = json.loads((args.graph / "hush-batched.json").read_text())
    if hashes["hush-step.onnx"] != STEP_SHA256 or hashes["hush-batched.onnx"] != batch["sha256"]:
        raise ValueError("Hush graph hash mismatch")
    args.out.mkdir(parents=True)
    providers = ort.get_available_providers()
    report = dict(device=chip, os=platform.mac_ver()[0], onnxruntime=ort.__version__,
                  available=providers, graphs=hashes, records=[])
    cases = [(CPU, None, None)]
    if XNN in providers:
        cases.append((XNN, None, None))
    cases += [(COREML, fmt, units) for fmt in ("MLProgram", "NeuralNetwork")
              for units in ("CPUAndGPU", "ALL", "CPUOnly")]
    for ep, fmt, units in cases:
        for model in hashes:
            label = "-".join(filter(None, (Path(model).stem, ep, fmt, units)))
            row = dict(id=label, graph=model, requested=ep, format=fmt, units=units)
            if ep not in providers:
                row.update(status="unavailable")
            else:
                cmd = [sys.executable, "-B", str(Path(__file__).resolve()), str(args.out),
                       "--graph", str(args.graph), "--steps", str(args.steps),
                       "--worker", json.dumps(row)]
                try:
                    with (args.out / (label+".log")).open("w") as log:
                        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
                    row = json.loads((args.out / (label+".json")).read_text())
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                    row.update(status="worker_timeout" if isinstance(exc, subprocess.TimeoutExpired)
                               else "worker_failed", code=getattr(exc, "returncode", None))
            report["records"].append(row)
            save(args.out / "summary.json", report)
            print(label, row["status"], row.get("profile", {}).get("executed_nodes", {}),
                  [round(t["median_wall_us"]) for t in row.get("timings", [])],
                  row.get("error", "")[:120], flush=True)
    if any(r["status"] != "ok" for r in report["records"] if r["requested"] == CPU):
        raise RuntimeError("CPU controls did not complete")


if __name__ == "__main__":
    main()
