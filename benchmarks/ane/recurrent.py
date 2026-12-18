"""Export the Hush five-GRU step, with one independent stream per W column."""
import argparse
import hashlib
import json
from pathlib import Path

import coremltools as ct
from coremltools.converters.mil.mil import Builder as mb
import numpy as np

if __package__:
    from .export import Weights
else:
    from export import Weights


def build(weights, batch, precision):
    def shape(c):
        return (1, c, 1, batch)

    ins = {"x": shape(128), **{f"h{i}": shape(256) for i in range(5)}}
    outs = {**{f"y{i}": shape(256) for i in range(5)}, "erb": shape(128), "proj": shape(640)}

    def project(x, key, n, m, name, groups=1, output=False):
        # The ONNX Einsum matrices have [group,input,output] order.
        w = weights(key + ".1", groups, n, m)
        filt = np.ascontiguousarray(w.transpose(0, 2, 1).reshape(groups * m, n, 1, 1))
        value = mb.conv(x=x, weight=filt, groups=groups, name=name + "_mat")
        return (mb.tanh if output else mb.relu)(x=value, name=name)

    def cell(x, prev, index):
        key = ("enc.128", "erb.43", "df.38", "df.45", "df.52")[index]
        bias = weights(key + ".3", 2, 768)

        def gates(src, side):
            w = weights(f"{key}.{side+1}", 768, 256, 1, 1)
            linear = mb.conv(x=src, weight=w, bias=bias[side],
                             name=f"gru{index}_{'W' if side == 0 else 'R'}")
            return mb.split(x=linear, num_splits=3, axis=1)

        wz, wr, wh = gates(x, 0)
        rz, rr, rh = gates(prev, 1)
        z = mb.sigmoid(x=mb.add(x=wz, y=rz))
        r = mb.sigmoid(x=mb.add(x=wr, y=rr))
        # ONNX linear_before_reset=1: r multiplies both Rh @ prev and Rbh.
        h = mb.tanh(x=mb.add(x=wh, y=mb.mul(x=r, y=rh)))
        return mb.add(x=mb.mul(x=z, y=prev),
                      y=mb.mul(x=mb.sub(x=np.float32(1), y=z), y=h),
                      name=f"y{index}")

    @mb.program(input_specs=[mb.TensorSpec(shape=s) for s in ins.values()],
                opset_version=ct.target.macOS15)
    def program(x, h0, h1, h2, h3, h4):
        y0 = cell(project(x, "enc.108", 128, 256, "enc_in"), h0, 0)
        shared = project(y0, "enc.146", 256, 128, "shared")
        y1 = cell(project(shared, "erb.23", 128, 256, "erb_in"), h1, 1)
        erb = project(y1, "erb.61", 256, 128, "erb")
        y2 = cell(project(shared, "df.14", 16, 32, "df_in", groups=8), h2, 2)
        y3 = cell(y2, h3, 3)
        y4 = cell(y3, h4, 4)
        proj = project(y4, "df.73", 256, 640, "proj", output=True)
        return y0, y1, y2, y3, y4, erb, proj

    model = ct.convert(program, source="milinternal", convert_to="mlprogram",
                       minimum_deployment_target=ct.target.macOS15,
                       inputs=[ct.TensorType(name=k, shape=s, dtype=np.float32) for k,s in ins.items()],
                       outputs=[ct.TensorType(name=k, dtype=np.float32) for k in outs],
                       compute_precision=ct.precision.FLOAT16 if precision == "fp16" else ct.precision.FLOAT32,
                       skip_model_load=True)
    description = model.get_spec().description
    for fields, expected in ((description.input, ins), (description.output, outs)):
        shapes = {f.name: tuple(f.type.multiArrayType.shape) for f in fields}
        if shapes != expected or any(f.type.multiArrayType.dataType != ct.proto.FeatureTypes_pb2.ArrayFeatureType.FLOAT32
                                     for f in fields):
            raise ValueError(f"Invalid Core ML interface {shapes}, expected {expected}")
    return model, ins, outs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--batches", nargs="+", type=int, default=[1,8,32,64,128])
    parser.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    args = parser.parse_args()
    if not all(1 <= n <= 128 for n in args.batches):
        parser.error("batch must be in [1,128]")
    w = Weights(args.graph)
    hashes = {name: hashlib.sha256((args.graph/name).read_bytes()).hexdigest()
              for name in ("graph.bin", "graph.json")}
    args.out.mkdir(parents=True, exist_ok=True)
    for n in args.batches:
        stem = f"recurrent-tile-{n}-{args.precision}"
        path = args.out/(stem + ".mlpackage")
        if path.exists():
            raise FileExistsError(path)
        model, ins, outs = build(w, n, args.precision)
        model.save(str(path))
        meta = dict(source=hashes, coremltools=ct.__version__, part="recurrent",
                    streams=n, precision=args.precision, inputs=ins, outputs=outs,
                    state_order=["encoder", "erb", "df0", "df1", "df2"])
        (args.out/(stem + ".json")).write_text(json.dumps(meta, indent=2)+"\n")
        print(stem, flush=True)


if __name__ == "__main__":
    main()
