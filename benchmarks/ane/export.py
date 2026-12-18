"""Export fixed-shape Hush convolution subgraphs for the isolated Core ML study.

Run on the M5 Pro with Python 3.11, coremltools and NumPy. The source directory
must be the unmodified output of monitor_export (graph.json and graph.bin).
All feature interfaces use Float32. The caller selects MLComputeUnits separately.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import coremltools as ct
from coremltools.converters.mil.mil import Builder as mb
import numpy as np


class Weights:
    def __init__(self, folder):
        self.index = json.loads((folder / "graph.json").read_text())
        self.data = np.fromfile(folder / "graph.bin", dtype="<f4")

    def __call__(self, key, *shape):
        start, length = self.index[key]
        if (type(start) is not int or type(length) is not int or start < 0
                or length != math.prod(shape) or start + length > self.data.size):
            raise ValueError(f"Invalid Hush initializer {key}, expected {shape}")
        array = self.data[start:start + length]
        if not np.isfinite(array).all():
            raise ValueError(f"Nonfinite Hush initializer {key}")
        return array.reshape(shape).copy()


def build(w, part, layout, n, precision):
    # 'tile' folds the three causal rows into channels. The spatial height
    # carries independent streams, all filters and strides have height 1.
    tile = layout == "tile"
    def shape(c, f, t=1):
        return (1,c*t,n,f) if tile else (n,c,t,f)
    def point(x, key, name):
        return mb.relu(x=mb.conv(x=x, weight=w(key+".1",16,16,1,1),
                                 bias=w(key+".2",16)), name=name)
    def separable(x, prefix, index, name, stride=1, up=False):
        weight = w(f"{prefix}.{index}.1",16,1,1,3)
        # The right crop of zero reproduces padding=1, output_padding=1
        # in the original stride-2 transposed 1-D depthwise convolution.
        op = mb.conv_transpose if up else mb.conv
        depth = op(x=x, weight=weight, groups=16, strides=[1,stride],
                   pad_type="custom", pad=[0,0,1,0 if up else 1])
        return point(depth,f"{prefix}.{index+1}",name)

    skip = {f"e{i}":shape(16,f) for i,f in enumerate((32,16,8,8))}
    if part in ("stem","enc"):
        ins = {"erb":shape(1,32,3),"spec":shape(2,64,3)}
        outs = {"e0":skip["e0"]} if part=="stem" else {
            **skip,"c0":shape(16,64),"c1":shape(16,32)}
        dims = (16,3,1,3) if tile else (16,1,3,3)

        @mb.program(input_specs=[mb.TensorSpec(shape=s) for s in ins.values()],
                    opset_version=ct.target.macOS15)
        def program(erb, spec):
            e0 = mb.relu(x=mb.conv(x=erb,weight=w("enc.17.1",*dims),
                                  bias=w("enc.17.2",16),pad_type="custom",
                                  pad=[0,0,1,1]),name="e0")
            if part=="stem":
                return e0
            e1 = separable(e0,"enc",19,"e1",2)
            e2 = separable(e1,"enc",22,"e2",2)
            e3 = separable(e2,"enc",25,"e3")
            c0 = point(mb.conv(x=spec,weight=w("enc.45.1",*dims),groups=2,
                               pad_type="custom",pad=[0,0,1,1]),"enc.46","c0")
            c1 = separable(c0,"enc",48,"c1",2)
            return e0,e1,e2,e3,c0,c1
    else:
        ins = {"x":shape(16,8),**skip}
        outs = {"mask":shape(1,32)}

        @mb.program(input_specs=[mb.TensorSpec(shape=s) for s in ins.values()],
                    opset_version=ct.target.macOS15)
        def program(x,e0,e1,e2,e3):
            for j,branch in enumerate((e3,e2,e1,e0)):
                residual = point(branch,f"erb.{81+6*j}",f"skip_{j}")
                x = mb.add(x=x,y=residual)
                if j < 3:
                    x = separable(x,"erb",84+6*j,f"decode_{j}",2 if j else 1,j>0)
            logits = mb.conv(x=x,weight=w("erb.102.1",1,16,1,3),
                             bias=w("erb.102.2",1),pad_type="custom",pad=[0,0,1,1])
            return mb.sigmoid(x=logits,name="mask")

    model = ct.convert(program, source="milinternal",convert_to="mlprogram",
                       minimum_deployment_target=ct.target.macOS15,
                       inputs=[ct.TensorType(name=k,shape=s,dtype=np.float32) for k,s in ins.items()],
                       outputs=[ct.TensorType(name=k,dtype=np.float32) for k in outs],
                       compute_precision=(ct.precision.FLOAT16 if precision=="fp16"
                                          else ct.precision.FLOAT32),
                       skip_model_load=True)
    desc = model.get_spec().description
    for features,expected in ((desc.input,ins),(desc.output,outs)):
        actual = {f.name:tuple(f.type.multiArrayType.shape) for f in features}
        if actual!=expected or any(f.type.multiArrayType.dataType!=ct.proto.FeatureTypes_pb2.ArrayFeatureType.FLOAT32
                                   for f in features):
            raise ValueError(f"Unexpected converted interface {actual} vs {expected}")
    return model,ins,outs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--batches",nargs="+",type=int,default=[1,4,8,16,32,64,128])
    parser.add_argument("--layouts",nargs="+",choices=("batch","tile"),default=["batch","tile"])
    parser.add_argument("--precision",nargs="+",choices=("fp16","fp32"),default=["fp16"])
    parser.add_argument("--parts",nargs="+",choices=("stem","enc","dec"),default=["stem","enc","dec"])
    args=parser.parse_args()
    if not all(1<=n<=128 for n in args.batches):
        parser.error("batch sizes must lie in 1..128")
    w=Weights(args.graph)
    hashes={f:hashlib.sha256((args.graph/f).read_bytes()).hexdigest() for f in ("graph.bin","graph.json")}
    args.out.mkdir(parents=True,exist_ok=True)
    for precision in args.precision:
        for layout in args.layouts:
            for n in args.batches:
                for part in args.parts:
                    name=f"{part}-{layout}-{n}-{precision}"
                    path=args.out/(name+".mlpackage")
                    if path.exists():
                        raise FileExistsError(path)
                    model,ins,outs=build(w,part,layout,n,precision)
                    model.save(str(path))
                    meta=dict(source=hashes,coremltools=ct.__version__,part=part,layout=layout,
                              streams=n,precision=precision,inputs=ins,outputs=outs)
                    (args.out/(name+".json")).write_text(json.dumps(meta,indent=2)+"\n")
                    print(name,flush=True)


if __name__=="__main__":
    main()
