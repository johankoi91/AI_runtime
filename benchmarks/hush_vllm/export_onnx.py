"""Export the benchmark's stateful Hush graph from the three original ONNX files."""
import argparse
import copy
import hashlib
from pathlib import Path
import tarfile

import numpy as np
import onnx
from onnx import TensorProto, helper as h, numpy_helper

# Published in benchmarks/hush_vllm/model.json with onnx 1.19.1.
STEP_SHA256 = "f728fb3ac6c71247c9f13e5351aa6adef0ca33eec27cd7daa26e64a9e65ceed0"
FILES = {"enc": "enc.onnx", "erb": "erb_dec.onnx", "df": "df_dec.onnx"}
FEATURES = {"feat_erb": [1, 1, 1, 32], "feat_spec": [1, 2, 1, 64]}
OUTPUTS = {"m": [1, 1, 1, 32], "coefs": [1, 1, 64, 10]}
PADS = {"feat_erb": "erb_pad", "feat_spec": "spec_pad"}
GRUS = {"enc": ["enc_gru"], "erb": ["erb_gru"], "df": ["df_gru0", "df_gru1", "df_gru2"]}
STATES = {"erb_pad": [1, 1, 2, 32], "spec_pad": [1, 2, 2, 64],
          **{key: [1, 1, 256] for group in GRUS.values() for key in group}}
INPUTS = {**FEATURES, **{"state_" + k: v for k, v in STATES.items()}}
RESULTS = {**OUTPUTS, **{"next_" + k: v for k, v in STATES.items()}}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def floats(name, shape):
    return h.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def build(models):
    """Namespace all private values, connect encoder skips, and expose recurrent state."""
    nodes, weights = [], []
    for key, n in (("start", 1), ("end", 3), ("axis", 2)):
        weights.append(numpy_helper.from_array(np.array([n], dtype=np.int64), "history_" + key))
    for stage, model in models.items():
        graph = model.graph
        require(model.opset_import == models["enc"].opset_import, "incompatible ONNX opsets")
        graph_inputs = {v.name for v in graph.input}
        if stage == "enc":
            require(graph_inputs == set(FEATURES), "unexpected Hush features")
        else:
            require(graph_inputs <= {x.name for x in models["enc"].graph.output}, "missing skip connection")

        def qualify(name):
            if not name or name in FEATURES or name in OUTPUTS:
                return name
            return ("enc" if name in graph_inputs else stage) + "/" + name

        for tensor in graph.initializer:
            row = copy.deepcopy(tensor)
            row.name = qualify(tensor.name)
            weights.append(row)
        gru_index = 0
        for source in graph.node:
            node = copy.deepcopy(source)
            node.name = stage + "/" + source.name
            node.input[:] = [qualify(x) for x in source.input]
            node.output[:] = [qualify(x) for x in source.output]
            if node.op_type == "Pad":
                require(stage == "enc" and node.input[0] in PADS, "unexpected temporal padding")
                state = PADS[node.input[0]]
                # [t-2, t-1] concatenated with t feeds the unmodified 3x3 conv.
                # The next history is [t-1, t], including for multi-channel spectra.
                nodes.append(h.make_node("Concat", ["state_" + state, node.input[0]],
                                         [node.output[0]], axis=2, name=node.name))
                nodes.append(h.make_node("Slice", [node.output[0], "history_start", "history_end",
                                                    "history_axis"], ["next_" + state], name="roll_" + state))
                continue
            if node.op_type == "GRU":
                state = GRUS[stage][gru_index]
                gru_index += 1
                attrs = {a.name: h.get_attribute_value(a) for a in node.attribute}
                require(attrs.get("hidden_size") == 256 and attrs.get("linear_before_reset") == 1
                        and len(node.input) == 6 and not node.input[4] and len(node.output) == 2,
                        "unexpected recurrent operator")
                node.input[5] = "state_" + state
                node.output[1] = "next_" + state
            nodes.append(node)
        require(gru_index == len(GRUS[stage]), "unexpected number of GRUs")

    # Drop obsolete padding constants, zero hidden-state constructors and the
    # unused lsnr head. No trained matrix serving m or coefs is changed.
    needed = set(RESULTS)
    keep = []
    for node in reversed(nodes):
        if needed.intersection(node.output):
            keep.append(node)
            needed.update(name for name in node.input if name)
    graph = h.make_graph(list(reversed(keep)), "hush_step",
                         [floats(k, v) for k, v in INPUTS.items()],
                         [floats(k, v) for k, v in RESULTS.items()],
                         [t for t in weights if t.name in needed])
    model = h.make_model(graph, opset_imports=models["enc"].opset_import,
                         ir_version=models["enc"].ir_version, producer_name="VoiceFlow")
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    require(args.bundle.resolve() != args.output.resolve(), "output would overwrite the bundle")
    models = {}
    with tarfile.open(args.bundle) as archive:
        for stage, name in FILES.items():
            matches = [m for m in archive if m.isfile() and Path(m.name).name == name]
            require(len(matches) == 1, f"expected exactly one {name} in the Hush archive")
            with archive.extractfile(matches[0]) as stream:
                models[stage] = onnx.load_model_from_string(stream.read())

    raw = build(models).SerializeToString()
    digest = hashlib.sha256(raw).hexdigest()
    require(digest == STEP_SHA256, f"unexpected Hush graph SHA-256 {digest} with onnx {onnx.__version__}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(raw)
    print(f"{digest}  {args.output}")


if __name__ == "__main__":
    main()
