"""Export vLLM's FP32 HushStep with one dynamic row per independent audio stream.

Run from the comparison directory after monitor_export and export_onnx.py:
    python -B /path/to/benchmarks/hush_vllm/export_batched.py graph
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from export_onnx import INPUTS, RESULTS, STEP_SHA256
from hush_torch import HushStep


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])


def single_step(reference, row):
    args = {}
    start = 0
    for name, shape in INPUTS.items():
        stop = start + math.prod(shape)
        args[name] = row[start:stop].reshape(shape)
        start = stop
    values = reference.run(list(RESULTS), args)
    return np.concatenate([value.ravel() for value in values])


def check(reference, batch):
    # Exercise every width twice and change the lane order. Reference rows
    # keep their own independent states, including nonzero initial history.
    rng = np.random.default_rng(20261217)
    x = rng.uniform(-.25, .25, (32, 1760)).astype(np.float32)
    ref = x.copy()
    errors = dict(mask=0., coefs=0., convolution_history=0., gru=0.)
    for n in [*range(1, 33), *range(32, 0, -1)]:
        ids = rng.permutation(32)[:n]
        ref[ids, :160] = x[ids, :160] = rng.standard_normal((n, 160)).astype(np.float32)
        expected = np.stack([single_step(reference, row) for row in ref[ids]])
        actual, = batch.run(["result"], {"packed": x[ids]})
        if (actual.shape != (n, 2272) or actual.dtype != np.float32
                or not np.isfinite(actual).all() or not np.isfinite(expected).all()):
            raise ValueError("invalid batched Hush output")
        for name, lo, hi in (("mask", 0, 32), ("coefs", 32, 672),
                             ("convolution_history", 672, 992), ("gru", 992, 2272)):
            delta = float(np.max(np.abs(actual[:, lo:hi] - expected[:, lo:hi])))
            if delta > (0 if name == "convolution_history" else 2e-4):
                raise ValueError(f"batch width {n}, {name} error {delta}")
            errors[name] = max(errors[name], delta)
        x[ids, 160:] = actual[:, 672:]
        ref[ids, 160:] = expected[:, 672:]
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path, nargs="?", default=Path("graph"))
    directory = parser.parse_args().graph
    original = directory / "hush-step.onnx"
    if sha(original) != STEP_SHA256:
        raise ValueError("unexpected single-stream Hush checkpoint")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    graph = HushStep(directory).eval()
    target = directory / "hush-batched.onnx"
    record = target.with_suffix(".json")
    if target.exists() or record.exists():
        raise FileExistsError("use a fresh graph directory")
    import io
    out = io.BytesIO()
    with torch.inference_mode():
        torch.onnx.export(graph, torch.zeros((8, 1760)), out, opset_version=17,
                          dynamo=False, input_names=["packed"], output_names=["result"],
                          dynamic_axes={"packed": {0: "N"}, "result": {0: "N"}})
    model = onnx.load_model_from_string(out.getvalue())
    # Dynamic shape propagation through grouped convolutions and reshapes
    # may otherwise leave the fixed output feature count symbolic.
    model.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 2272
    onnx.checker.check_model(model, full_check=True)
    raw = model.SerializeToString()
    errors = check(session(original), session(raw))
    target.write_bytes(raw)
    evidence = dict(onnx=onnx.__version__, onnxruntime=ort.__version__, torch=torch.__version__,
                    source_sha256={p.name: sha(p) for p in
                                   (original, directory / "graph.json", directory / "graph.bin")},
                    sha256=sha(target), widths=list(range(1, 33)), batches=64, rows=1056,
                    max_abs_error=errors)
    record.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    print(record.read_text())


if __name__ == "__main__":
    main()
