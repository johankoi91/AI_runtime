"""Export the same Hush convolution signatures as NeuralNetwork protobufs.

Features and checkpoint values stay FP32. Execution precision and device
placement are up to Core ML. The pointwise control uses enc.20 without ReLU.
"""
import argparse
import hashlib
import json
from pathlib import Path
import coremltools as ct

if __package__:
    from .export import Weights
else:
    from export import Weights


def build(w,part,layout,n):
    spec=ct.proto.Model_pb2.Model()
    spec.specificationVersion=4
    nn=spec.neuralNetwork
    nn.arrayInputShapeMapping=1   # EXACT_ARRAY_MAPPING
    tile=layout=="tile"

    def shape(channels,width,history=1):
        return (1,channels*history,n,width) if tile else (n,channels,history,width)

    def layer(inputs,out):
        node=nn.layers.add()
        node.name=out
        node.input.extend(inputs)
        node.output.append(out)
        return node

    def conv(src,dst,key,dims,groups=1,stride=1,bias=True,up=False):
        out,channels,h,k=dims
        weights=w(key+".1",*dims)
        if up:
            # A final zero tap makes the stride-two crop symmetric and
            # reproduces the original one-sample right output padding.
            import numpy as np
            weights=np.pad(weights,((0,0),(0,0),(0,0),(0,1)))
            k+=1
        c=layer([src],dst).convolution
        c.outputChannels=out
        c.kernelChannels=channels*groups if up else channels
        c.nGroups=groups
        c.kernelSize.extend([h,k])
        c.stride.extend([1,stride])
        c.dilationFactor.extend([1,1])
        c.isDeconvolution=up
        c.valid.SetInParent()
        if k>1:
            edges=c.valid.paddingAmounts.borderAmounts
            edges.add(startEdgeSize=0,endEdgeSize=0)
            edges.add(startEdgeSize=1,endEdgeSize=1)
        c.weights.floatValue.extend(weights.reshape(-1).tolist())
        if bias:
            c.hasBias=True
            c.bias.floatValue.extend(w(key+".2",out).tolist())
        return dst

    def relu(src,dst):
        layer([src],dst).activation.ReLU.SetInParent()
        return dst

    def point(src,dst,key):
        return relu(conv(src,dst+"_conv",key,(16,16,1,1)),dst)

    def sep(src,dst,key,index,stride=1,up=False):
        depth=conv(src,dst+"_depth",f"{key}.{index}",(16,1,1,3),
                   groups=16,stride=stride,bias=False,up=up)
        return point(depth,dst,f"{key}.{index+1}")

    skips={f"e{i}":shape(16,f) for i,f in enumerate((32,16,8,8))}
    if part=="point":
        ins={"x":shape(16,16)}
        outs={"y":shape(16,16)}
        conv("x","y","enc.20",(16,16,1,1))
    elif part in ("stem","enc"):
        ins={"erb":shape(1,32,3)}
        if part=="enc": ins["spec"]=shape(2,64,3)
        outs={"e0":skips["e0"]}
        dims=(16,3,1,3) if tile else (16,1,3,3)
        relu(conv("erb","first","enc.17",dims),"e0")
        if part=="enc":
            outs={**skips,"c0":shape(16,64),"c1":shape(16,32)}
            sep("e0","e1","enc",19,2)
            sep("e1","e2","enc",22,2)
            sep("e2","e3","enc",25)
            conv("spec","spectral","enc.45",dims,groups=2,bias=False)
            point("spectral","c0","enc.46")
            sep("c0","c1","enc",48,2)
    elif part=="dec":
        ins={"x":shape(16,8),**skips}
        outs={"mask":shape(1,32)}
        x="x"
        for j,branch in enumerate(("e3","e2","e1","e0")):
            residual=point(branch,f"skip_{j}",f"erb.{81+6*j}")
            merged=f"merged_{j}"
            layer([x,residual],merged).add.SetInParent()
            x=merged
            if j<3:
                x=sep(x,f"decode_{j}","erb",84+6*j,2 if j else 1,j>0)
        conv(x,"logits","erb.102",(1,16,1,3))
        layer(["logits"],"mask").activation.sigmoid.SetInParent()
    else:
        raise ValueError(part)

    for fields,features in ((spec.description.input,ins),(spec.description.output,outs)):
        for name,dims in features.items():
            f=fields.add()
            f.name=name
            f.type.multiArrayType.shape.extend(dims)
            f.type.multiArrayType.dataType=ct.proto.FeatureTypes_pb2.ArrayFeatureType.FLOAT32
    return spec,ins,outs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("graph",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--batches",nargs="+",type=int,default=[1,4,8,16,32,64,128])
    p.add_argument("--layouts",nargs="+",choices=["batch","tile"],default=["batch","tile"])
    p.add_argument("--parts",nargs="+",choices=["stem","enc","dec","point"],
                   default=["stem","enc","dec","point"])
    p.add_argument("--single",action="store_true",help="write .mlmodel instead of .mlpackage")
    opts=p.parse_args()
    if not all(1<=n<=128 for n in opts.batches):
        p.error("batch sizes must be 1..128")
    w=Weights(opts.graph)
    hashes={f:hashlib.sha256((opts.graph/f).read_bytes()).hexdigest() for f in ("graph.bin","graph.json")}
    opts.out.mkdir(parents=True,exist_ok=True)
    for n in opts.batches:
        for layout in opts.layouts:
            for part in opts.parts:
                stem=f"{part}-{layout}-{n}-fp32"
                path=opts.out/(stem+(".mlmodel" if opts.single else ".mlpackage"))
                if path.exists():
                    raise FileExistsError(path)
                spec,ins,outs=build(w,part,layout,n)
                ct.models.utils.save_spec(spec,str(path))
                meta=dict(part=part,layout=layout,streams=n,format="neuralNetwork",
                          inputs=ins,outputs=outs,source=hashes,precision="fp32",
                          coremltools=ct.__version__,layers=len(spec.neuralNetwork.layers))
                (opts.out/(stem+".json")).write_text(json.dumps(meta,indent=2)+"\n")
                print(path,flush=True)


if __name__=="__main__":
    main()
