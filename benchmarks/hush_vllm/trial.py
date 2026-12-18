"""One fresh process per Hush engine, stream count and trial."""

import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

GRAPH = Path("graph")
LIBRARY = Path("libvoiceflow_bench.dylib").resolve()
FRAME = 160
WARMUP = 32


class Bridge:
    def __init__(self, streams):
        lib = self.lib = ct.CDLL(str(LIBRARY))
        ptr, integer, string = ct.c_void_p, ct.c_int, ct.c_char_p
        for key, args, result in (
            ("vf_create", [string, string, string, integer], ptr),
            ("vf_destroy", [ptr], None), ("vf_last_error", [], string),
            ("vf_samples", [ptr], integer), ("vf_steps", [ptr], integer),
            ("vf_reset", [ptr], integer), ("vf_start", [ptr], integer),
            ("vf_join", [ptr], integer),
            ("vf_pre", [ptr, integer, ptr], integer),
            ("vf_native", [ptr, integer, ptr, ptr], integer),
            ("vf_scalar", [ptr, integer, ptr, ptr], integer),
            ("vf_post", [ptr, integer, ptr, ptr, ptr], integer),
            ("vf_finish", [ptr, ptr, ptr, ptr, ptr], integer),
        ):
            func = getattr(lib, key)
            func.argtypes, func.restype = args, result
        self.handle = lib.vf_create(*(os.fsencode(os.environ[name]) for name in
                                      ("HUSH_MODEL_BUNDLE", "A", "B")), streams)
        if not self.handle:
            raise RuntimeError(lib.vf_last_error().decode())
        self.count = streams
        self.samples = lib.vf_samples(self.handle)
        self.ticks = lib.vf_steps(self.handle)
        if self.ticks != math.ceil(self.samples / FRAME) + 1 or self.ticks <= WARMUP:
            raise RuntimeError("inconsistent number of Hush frames")

    def call(self, fn, *args):
        if fn(self.handle, *args):
            raise RuntimeError(self.lib.vf_last_error().decode())

    def close(self):
        self.lib.vf_destroy(self.handle)


class OnnxEngine:
    def __init__(self, x, y):
        import onnxruntime as ort
        from export_onnx import INPUTS, RESULTS, STEP_SHA256
        path = GRAPH / "hush-step.onnx"
        if hashlib.sha256(path.read_bytes()).hexdigest() != STEP_SHA256:
            raise ValueError("unexpected ONNX checkpoint")
        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        for pool in ("intra", "inter"):
            options.add_session_config_entry(f"session.{pool}_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        if self.session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError("unexpected ONNX Runtime provider")
        # Bind fixed input and output memory once, including recurrent tensors.
        self.bindings = []
        for src, dst in zip(x, y):
            binding = self.session.io_binding()
            for row, signature, bind in ((src, INPUTS, binding.bind_input),
                                         (dst, RESULTS, binding.bind_output)):
                index = 0
                for name, shape in signature.items():
                    bind(name, "cpu", 0, np.float32, shape, row.ctypes.data + 4 * index)
                    index += math.prod(shape)
                if index != len(row):
                    raise ValueError("incorrect ONNX row width")
            self.bindings.append(binding)

    def __call__(self, x, y):
        for binding in self.bindings:
            self.session.run_with_iobinding(binding)


def prepare_engine(name, bridge, x, y):
    if name in ("scalar", "voiceflow"):
        fn = bridge.lib.vf_scalar if name == "scalar" else bridge.lib.vf_native
        src, dst = x.ctypes.data, y.ctypes.data
        return lambda tick: bridge.call(fn, tick, src, dst), None
    if name == "onnxruntime":
        engine = OnnxEngine(x, y)
    elif name in ("vllm", "torch"):
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        if name == "vllm":
            from vllm_engine import VllmEngine
            engine = VllmEngine(GRAPH, len(x))
        else:
            from hush_torch import HushStep
            model = HushStep(GRAPH).eval()
            tensor = torch.from_numpy(x)

            @torch.inference_mode()
            def engine(x, y):
                y[:] = model(tensor).numpy()

        if (torch.get_num_threads(), torch.get_num_interop_threads()) != (1, 1):
            raise RuntimeError("PyTorch CPU thread count changed")
    else:
        raise ValueError(name)
    return lambda tick: engine(x, y), engine if name == "vllm" else None


def p99(values):
    return float(np.quantile(values, .99, method="inverted_cdf"))


def check_accuracy(reference, graph, raw, wet, features, samples):
    def compare(x, y):
        if x.shape != y.shape or not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("inconsistent or non-finite results")
        return float(np.max(np.abs(x - y)))

    with np.load(reference, allow_pickle=False) as gold:
        if not np.array_equal(features, gold["features"]) or samples != int(gold["samples"]):
            raise RuntimeError("input features or clip length changed")
        expected = gold["graph"]
        errors = {key: compare(graph[:, :, a:b], expected[:, :, a:b])
                  for key, a, b in (("mask", 0, 32), ("coefs", 32, 672),
                                    ("history", 672, 992), ("gru", 992, 2272))}
        for key, actual in (("raw", raw), ("wet", wet)):
            # Drop the analysis-only first tick and trim the last frame.
            def clip(pcm):
                return pcm[1:].transpose(1, 0, 2).reshape(pcm.shape[1], -1)[:, :samples]
            errors[key] = compare(clip(actual), clip(gold[key]))
    return errors


def exercise(name, bridge, reference, output, smoke):
    n, ticks = bridge.count, bridge.ticks
    if smoke:
        ticks = min(64, ticks)
    x = np.empty((n, 1760), np.float32)
    y = np.empty((n, 2272), np.float32)
    run, vllm = prepare_engine(name, bridge, x, y)
    features, graph, raw, wet = [np.full((ticks, n, width), np.nan, np.float32)
                                 for width in (160, 2272, FRAME, FRAME)]
    src, dst = x.ctypes.data, y.ctypes.data
    pcm = [(a.ctypes.data, b.ctypes.data) for a, b in zip(raw, wet)]
    lib, call = bridge.lib, bridge.call
    if name != "scalar":
        call(lib.vf_reset)
        for tick in range(WARMUP):
            call(lib.vf_pre, tick, src)
            run(tick)
            call(lib.vf_post, tick, dst, *pcm[tick])
    call(lib.vf_reset)
    if vllm:
        vllm.begin()
    timed = name != "scalar" and not smoke
    latency = np.empty(ticks, np.float64)
    ready, playout = (np.empty(ticks - 1, np.float64) for _ in range(2))
    enhanced, delivered = (np.empty(ticks - 1, np.int32) for _ in range(2))
    before = resource.getrusage(resource.RUSAGE_SELF)
    if timed:
        call(lib.vf_start)
    for tick in range(ticks):
        call(lib.vf_pre, tick, src)
        begin = time.perf_counter_ns()
        run(tick)
        end = time.perf_counter_ns()
        call(lib.vf_post, tick, dst, *pcm[tick])
        latency[tick] = (end - begin) / 1000
        graph[tick] = y
        features[tick] = x[:, :160]
    if timed:
        call(lib.vf_join)
    after = resource.getrusage(resource.RUSAGE_SELF)
    if timed:
        call(lib.vf_finish, ready.ctypes.data, playout.ctypes.data,
             enhanced.ctypes.data, delivered.ctypes.data)

    if name == "scalar":
        if not all(np.isfinite(arr).all() for arr in (features, graph, raw, wet)):
            raise RuntimeError("invalid reference")
        if n > 1 and len({lane.tobytes() for lane in features.transpose(1, 0, 2)}) != n:
            raise RuntimeError("independent streams required")
        np.savez(reference, features=features, graph=graph, raw=raw, wet=wet, samples=bridge.samples)
        return
    evidence = vllm.evidence(ticks) if vllm else None
    errors = check_accuracy(reference, graph, raw, wet, features, bridge.samples)
    valid = all(value <= (5e-5 if key in ("raw", "wet") else 2e-4)
                for key, value in errors.items())
    result = dict(engine=name, streams=n, pid=os.getpid(), ticks=ticks, smoke=smoke,
                  features_sha256=hashlib.sha256(features.tobytes()).hexdigest(),
                  max_abs=errors, accuracy_passed=valid, vllm=evidence)
    if timed:
        if (not np.isfinite(ready).all() or not np.isfinite(playout).all()
                or not np.isin(enhanced, [0, 1]).all()
                or np.any((enhanced == 1) & (ready > 30.000001))
                or np.any(delivered < 0) or np.any(delivered > FRAME)):
            raise ValueError("invalid timing or delivery evidence")
        expected = np.minimum(FRAME, bridge.samples - np.arange(ticks - 1) * FRAME)
        missing = int(np.maximum(expected - delivered, 0).sum()) * n
        if np.any(delivered > expected):
            raise ValueError("surplus audio samples")
        user = (after.ru_utime - before.ru_utime) * 1000
        system = (after.ru_stime - before.ru_stime) * 1000
        seconds = bridge.samples / 16000
        result.update(samples_per_stream=bridge.samples, user_ms=user, system_ms=system,
                      cpu_ms_per_audio_second=(user + system) / (seconds * n),
                      cpu_ms_per_scene_second=(user + system) / seconds,
                      graph_batch_mean_us=float(latency.mean()), graph_batch_p99_us=p99(latency),
                      ready_p99_ms=p99(ready), playout_p99_ms=p99(playout),
                      on_time_percent=float(enhanced.mean() * 100),
                      fallback_frames=int((1 - enhanced).sum()) * n,
                      missing_samples=missing,
                      trace=dict(graph_batch_us=latency.tolist(), ready_ms=ready.tolist(),
                                 playout_ms=playout.tolist(), enhanced=enhanced.tolist(),
                                 samples_per_lane=delivered.tolist()))
    output.write_text(json.dumps(result, allow_nan=False))
    if not valid:
        raise RuntimeError(f"numerical comparison failed: {errors}")


def main():
    name, streams, reference, output, mode = sys.argv[1:]
    bridge = Bridge(int(streams))
    try:
        exercise(name, bridge, Path(reference), Path(output), mode == "smoke")
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
