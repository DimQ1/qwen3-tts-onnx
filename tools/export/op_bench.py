"""Single-op graphs for GPU kernel experiments, timed by `qwen3tts bench-graph --model a.onnx,b.onnx [--graph]`.

    python tools/export/op_bench.py --dst models/exp/opbench

Each graph has fp16 activations and static shapes, so the C# bench binds every input/output on the device and can
capture it as a CUDA graph (no launch overhead). Graphs:
  mm-<kind>.onnx  the code predictor's 5 layers of M=1 matmuls (qkv 1024x4096, o 2048x1024, gate_up 1024x6144,
                  down 3072x1024; ~79 M weights), all fed by one input: ms/run -> effective weight bandwidth.
  small-<op>.onnx 100 chained tiny ops on [1,1,1024] (the per-kernel floor: norms, adds, reshapes).
"""
import argparse
import os

import numpy as np
from onnx import TensorProto, helper, numpy_helper, save

SHAPES = [(1024, 4096), (2048, 1024), (1024, 6144), (3072, 1024)]


def quant(w, bits, block):
    K, N = w.shape
    wt = w.T.reshape(N, K // block, block)
    qmax = 2 ** (bits - 1) - 1
    s = np.abs(wt).max(-1) / qmax
    q = (np.clip(np.round(wt / s[..., None]), -qmax - 1, qmax) + 2 ** (bits - 1)).astype(np.uint8)
    if bits == 4:
        q = q[..., 0::2] | (q[..., 1::2] << 4)
    return q, s.astype(np.float16).reshape(-1)


def model(nodes, inputs, outputs, inits):
    g = helper.make_graph(nodes, "bench", inputs, outputs, inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)])
    m.ir_version = 10
    return m


def mm(kind, layers=5):
    rng = np.random.default_rng(0)
    nodes, inits, outs, total = [], [], [], 0
    inputs = [helper.make_tensor_value_info(f"x{K}", TensorProto.FLOAT16, [1, K]) for K in (1024, 2048, 3072)]
    for l in range(layers):
        for i, (K, N) in enumerate(SHAPES):
            w = (rng.standard_normal((K, N)) * 0.02).astype(np.float32)
            o = f"y{l}_{i}"
            if kind == "fp16":
                inits.append(numpy_helper.from_array(w.astype(np.float16), f"w{l}_{i}"))
                nodes.append(helper.make_node("MatMul", [f"x{K}", f"w{l}_{i}"], [o]))
                total += w.size * 2
            else:
                bits, block = int(kind[3]), int(kind.split("-b")[1])
                q, s = quant(w, bits, block)
                inits += [numpy_helper.from_array(q, f"q{l}_{i}"), numpy_helper.from_array(s, f"s{l}_{i}")]
                nodes.append(helper.make_node("MatMulNBits", [f"x{K}", f"q{l}_{i}", f"s{l}_{i}"], [o], domain="com.microsoft",
                                              K=K, N=N, bits=bits, block_size=block, accuracy_level=0))
                total += q.nbytes + s.nbytes
            outs.append(helper.make_tensor_value_info(o, TensorProto.FLOAT16, [1, N]))
    return model(nodes, inputs, outs, inits), total


def small(op, n=100):
    nodes, inits = [], [numpy_helper.from_array(np.ones(1024, np.float16), "g")]
    x = "x"
    for i in range(n):
        o = f"t{i}"
        if op == "norm":
            nodes.append(helper.make_node("SimplifiedLayerNormalization", [x, "g"], [o], axis=-1, epsilon=1e-6, stash_type=1))
        elif op == "add":
            nodes.append(helper.make_node("Add", [x, "g"], [o]))
        x = o
    io = lambda name: helper.make_tensor_value_info(name, TensorProto.FLOAT16, [1, 1, 1024])
    return model(nodes, [io("x")], [io(x)], inits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", default="models/exp/opbench")
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    for kind in ["int8-b32", "int8-b128", "int4-b32", "int4-b128", "fp16"]:
        m, total = mm(kind)
        save(m, os.path.join(a.dst, f"mm-{kind}.onnx"))
        print(f"mm-{kind}: {total / 1e6:.1f} MB")
    for op in ["norm", "add"]:
        save(small(op), os.path.join(a.dst, f"small-{op}.onnx"))


if __name__ == "__main__":
    main()
