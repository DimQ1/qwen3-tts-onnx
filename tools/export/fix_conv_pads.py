"""Moves asymmetric Conv padding into an explicit Pad node.

torch's exporter folds the causal F.pad into Conv(pads=[k-1, 0]). cuDNN (frontend API, used by the ORT CUDA EP)
has no engine for asymmetric padding on some GPUs (sm_75: HEURISTIC_QUERY_FAILED), so the graph is rewritten as
Pad(constant 0) -> Conv(pads=0), which every EP runs natively. The rewrite is exact.
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper


def fix(path):
    m = onnx.load(path)
    g = m.graph
    new_nodes, n_fixed = [], 0
    for node in g.node:
        if node.op_type == "Conv":
            pads = next((list(a.ints) for a in node.attribute if a.name == "pads"), None)
            if pads and any(p != 0 for p in pads):
                rank = len(pads) // 2
                if pads[:rank] != pads[rank:]:
                    # causal 1-D padding [left, 0] -> Concat([zeros(1, Cin, left), x], axis=2).
                    # (A Pad node would be fused back into Conv by ORT's PadFusion optimizer.)
                    assert rank == 1 and pads[1] == 0, f"unexpected pads {pads} in {node.name}"
                    w = next(i for i in g.initializer if i.name == node.input[1])
                    groups = next((a.i for a in node.attribute if a.name == "group"), 1)
                    cin = w.dims[1] * groups
                    dtype = onnx.helper.tensor_dtype_to_np_dtype(w.data_type)
                    zname = f"{node.name}_causal_zeros"
                    g.initializer.append(numpy_helper.from_array(np.zeros((1, cin, pads[0]), dtype=dtype), zname))
                    padded = f"{node.input[0]}__padded_{n_fixed}"
                    new_nodes.append(helper.make_node("Concat", [zname, node.input[0]], [padded], name=f"{node.name}_causal_pad", axis=2))
                    node.input[0] = padded
                    for a in node.attribute:
                        if a.name == "pads":
                            del a.ints[:]
                            a.ints.extend([0] * len(pads))
                    n_fixed += 1
        new_nodes.append(node)
    del g.node[:]
    g.node.extend(new_nodes)
    onnx.checker.check_model(m)
    onnx.save(m, path)
    print(f"{path}: {n_fixed} Conv nodes rewritten")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        fix(p)
