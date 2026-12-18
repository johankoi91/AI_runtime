"""Check NeuralNetwork export against ML Program on matched FP32 CPU inputs."""
import json
import sys
from pathlib import Path
import numpy as np
import coremltools as ct

root = Path(sys.argv[1])
rows = []
for n in (1,4,8,16,32,64,128):
    for part in ("stem", "enc", "dec"):
        for layout in ("tile", "batch"):
            package = f"{part}-{layout}-{n}-fp32.mlpackage"
            rng = np.random.default_rng(122)
            outputs = []
            values = {}
            for directory in ("models","nn"):
                model = ct.models.MLModel(str(root/directory/package),
                                          compute_units=ct.ComputeUnit.CPU_ONLY)
                features = model.get_spec().description.input
                for v in features:
                    if v.name not in values:
                        values[v.name] = rng.uniform(-.5,.5,size=v.type.multiArrayType.shape).astype("float32")
                outputs.append(model.predict({v.name:values[v.name] for v in features}))
            a,b = outputs
            if set(a)!=set(b) or any(a[k].shape!=b[k].shape for k in a):
                raise ValueError(f"output schema mismatch for {package}")
            errors = {k:float(np.abs(a[k]-b[k]).max()) for k in a}
            if not all(v<=2e-4 for v in errors.values()):
                raise ValueError(f"CPU export mismatch for {package}: {errors}")
            rows.append(dict(package=package,errors=errors))
print(json.dumps(rows,allow_nan=False))
