"""One process per engine for the continuous, staggered Hush comparison."""

import argparse
import ctypes as ct
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import traceback


CAPACITY = 32
INPUT = 1760
OUTPUT = 2272
WARMUP = (1, 8, 32, 8, 1)
CALLBACK = ct.CFUNCTYPE(ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p)


def configure():
    if (platform.system() != "Darwin" or platform.machine() != "arm64" or
            subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                                    text=True).strip() != "Apple M5 Pro"):
        raise RuntimeError("Run on the native M5 Pro host")
    os.environ.update(
        HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1",
        VLLM_TARGET_DEVICE="cpu", VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_CPU_OMP_THREADS_BIND="nobind", VLLM_CPU_KVCACHE_SPACE="1",
        VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )


class ExternalGraph:
    """The C++ worker owns recurrent state and submits one packed row per lane."""

    def __init__(self, name):
        import numpy as np
        self.np = np
        self.failure = None
        self.widths = [0] * (CAPACITY + 1)
        self.providers = self.vllm = None
        x = np.zeros((CAPACITY, INPUT), np.float32)
        y = np.zeros((CAPACITY, OUTPUT), np.float32)
        if name == "onnxruntime":
            from trial import OnnxEngine
            engine = OnnxEngine(x, y)
            self.providers = engine.session.get_providers()

            def invoke(src, dst):
                # Keep all prebound addresses valid for the complete run.
                # The exported graph has a fixed batch dimension of one.
                n = len(src)
                x[:n] = src
                for i in range(n):
                    engine.session.run_with_iobinding(engine.bindings[i])
                dst[:] = y[:n]

            self.invoke = invoke
        else:
            import torch
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            from vllm_engine import VllmEngine
            self.vllm = self.invoke = VllmEngine(Path("graph"), CAPACITY)
            if (torch.get_num_threads(), torch.get_num_interop_threads()) != (1, 1):
                raise RuntimeError("unexpected PyTorch CPU thread count")
        # No state survives across these synthetic dry runs and the C++ clock.
        for n in WARMUP:
            self.invoke(x[:n], y[:n])
            if not np.isfinite(y[:n]).all():
                raise ValueError("non-finite warmup result")
        if self.vllm:
            self.vllm.begin()

    def callback(self, n, src, dst):
        # ctypes cannot propagate exceptions through a foreign worker stack.
        # An error must explicitly invalidate the trial.
        try:
            if self.failure is not None:
                return -1
            if not 1 <= n <= CAPACITY or not src or not dst:
                raise ValueError("invalid external Hush buffer")
            array = self.np.ctypeslib.as_array
            x = array((ct.c_float * (n * INPUT)).from_address(src)).reshape(n, INPUT)
            y = array((ct.c_float * (n * OUTPUT)).from_address(dst)).reshape(n, OUTPUT)
            self.invoke(x, y)
            self.widths[n] += 1
            return 0
        except BaseException:
            self.failure = traceback.format_exc()
            return -1

    def evidence(self):
        batches = sum(self.widths)
        rows = sum(n * count for n, count in enumerate(self.widths))
        return dict(
            batches=batches, rows=rows, providers=self.providers,
            vllm=self.vllm.evidence(batches, rows) if self.vllm else None,
            batch_histogram={str(n): count for n, count in enumerate(self.widths) if count},
            warmup_widths=list(WARMUP),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["voiceflow", "voiceflow_cpu", "onnxruntime", "vllm"])
    parser.add_argument("stage_ms", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--library", type=Path, default=Path("libcontinuous.dylib"))
    parser.add_argument("--native",action="store_true",help="extra ONNX Runtime C++ comparison")
    parser.add_argument("--streams",type=int,choices=(1,8,32,64),help="fixed stream count")
    parser.add_argument("--batched",action="store_true",help="dynamic ONNX batch graph")
    args = parser.parse_args()
    if args.batched and not args.native:
        parser.error("--batched requires --native")
    if args.native and args.engine!="onnxruntime":
        parser.error("--native requires onnxruntime")
    configure()
    if not 500 <= args.stage_ms <= (40000 if args.streams else 5000) or args.stage_ms % 10:
        parser.error("stage_ms must be a multiple of 10 from 500 through 5000, or up to 40000 with --streams")
    if args.output.exists():
        parser.error("choose a fresh result file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    paths = [os.fsencode(os.environ[key]) for key in ("HUSH_MODEL_BUNDLE", "A", "B")]
    versions = {key: version(key) for key in ("numpy", "torch", "vllm", "onnx", "onnxruntime")}
    versions["python"] = platform.python_version()
    external = args.engine in ("onnxruntime", "vllm")
    graph = ExternalGraph(args.engine) if external and not args.native else None
    if args.native:
        from export_onnx import STEP_SHA256
        import hashlib
        if hashlib.sha256(Path('graph/hush-step.onnx').read_bytes()).hexdigest()!=STEP_SHA256:
            raise RuntimeError("checkpoint mismatch")
        native=ct.CDLL(str(Path("libonnx_batch.dylib" if args.batched else "libonnx_compare.dylib").resolve()))
        if native.onnx_open()!=0:
            raise RuntimeError("native ONNX Runtime initialization failed")
        callback=CALLBACK(("onnx_apply",native))
    else:
        callback = CALLBACK(graph.callback) if graph else CALLBACK()
    library = ct.CDLL(str(args.library.resolve()))
    run = library.vf_continuous
    run.argtypes = [ct.c_char_p] * 3 + [ct.c_int, ct.c_char_p, ct.c_char_p, CALLBACK, ct.c_int]
    run.restype = ct.c_int
    status = run(*paths, args.stage_ms, args.engine.encode(), os.fsencode(args.output), callback, args.streams or 0)
    if graph and graph.failure:
        raise RuntimeError(graph.failure)
    if not args.output.is_file():
        raise RuntimeError(f"C++ trial exited with code {status} without a result")
    data = json.loads(args.output.read_text())
    if data.get("engine", args.engine) != args.engine:
        raise RuntimeError("C++ engine identity mismatch")
    proof = (graph.evidence() if graph else
             dict(batches=0, rows=0, providers=None, vllm=None,
                  batch_histogram={}, warmup_widths=[]))
    if args.native:
        counts=(ct.c_int*33)()
        native.onnx_close.argtypes=[ct.POINTER(ct.c_int)]
        native.onnx_close.restype=None
        native.onnx_close(counts)
        if args.batched:
            proof["batched"]=True
        proof.update(binding="C++",batches=sum(counts),rows=sum(i*k for i,k in enumerate(counts)),
                     providers=["CPUExecutionProvider"],warmup_widths=list(WARMUP),
                     batch_histogram={str(i):k for i,k in enumerate(counts) if k})
    proof.update(pid=os.getpid(), versions=versions)
    data.update(engine=args.engine, proof=proof)
    args.output.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    if status or not data.get("accuracy_pass", False):
        raise RuntimeError(f"C++ trial failed with code {status}. Preserved {args.output}")
    if external and (not proof["batches"] or proof["rows"] != data["frames"] + len(data["lanes"])):
        raise RuntimeError("external model invocation count mismatch")
    print(args.engine, args.output, proof["batches"], "callbacks,", proof["rows"], "rows")


if __name__ == "__main__":
    main()
