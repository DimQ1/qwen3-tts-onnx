"""CPU M=1 matmul kernels at the code predictor's shapes: effective weight bandwidth (GB/s) per kernel and thread count.

    python tools/export/bench_matmul.py [--threads 1 2 3 4 6]

A decode step is a chain of M=1 matmuls, so its speed is weight bytes / effective bandwidth. Comparing a kernel's
GB/s with the machine's memory bandwidth shows whether it is memory-bound (good) or compute/overhead-bound.
The chain has 5 layers like the code predictor (each layer: qkv 1024x4096, o 2048x1024, gate_up 1024x6144,
down 3072x1024) so the weights (~79 M parameters) do not fit in the cache.
"""
import argparse
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

SHAPES = [(1024, 4096), (2048, 1024), (1024, 6144), (3072, 1024)]


def quant(w, bits, block):
    K, N = w.shape
    wt = w.T.reshape(N, K // block, block)
    qmax = 2 ** (bits - 1) - 1
    s = np.abs(wt).max(-1) / qmax
    q = (np.clip(np.round(wt / s[..., None]), -qmax - 1, qmax) + 2 ** (bits - 1)).astype(np.uint8)
    if bits == 4:
        q = q[..., 0::2] | (q[..., 1::2] << 4)
    return q, s.astype(np.float32).reshape(-1)


def build(kind, layers=5, block=32, acc=4):
    rng = np.random.default_rng(0)
    nodes, inits, inputs = [], [], []
    x_names = []
    total = 0
    for l in range(layers):
        for i, (K, N) in enumerate(SHAPES):
            x = f"x{K}"
            if x not in x_names:
                x_names.append(x)
                inputs.append(helper.make_tensor_value_info(x, TensorProto.FLOAT, [1, K]))
            w = (rng.standard_normal((K, N)) * 0.02).astype(np.float32)
            out = f"y{l}_{i}"
            if kind == "fp32":
                inits.append(numpy_helper.from_array(w, f"w{l}_{i}"))
                nodes.append(helper.make_node("MatMul", [x, f"w{l}_{i}"], [out]))
                total += w.nbytes
            else:
                bits = 8 if kind.startswith("int8") else 4
                q, s = quant(w, bits, block)
                inits += [numpy_helper.from_array(q, f"q{l}_{i}"), numpy_helper.from_array(s, f"s{l}_{i}")]
                nodes.append(helper.make_node("MatMulNBits", [x, f"q{l}_{i}", f"s{l}_{i}"], [out], domain="com.microsoft",
                                              K=K, N=N, bits=bits, block_size=block, accuracy_level=acc))
                total += q.nbytes + s.nbytes
    outs = [n.output[0] for n in nodes]
    g = helper.make_graph(nodes, "bench", inputs, [helper.make_tensor_value_info(o, TensorProto.FLOAT, None) for o in outs], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)])
    m.ir_version = 10
    return m.SerializeToString(), total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, nargs="*", default=[1, 2, 3, 4, 6])
    ap.add_argument("--kinds", nargs="*", default=["fp32", "int8-b32", "int8-b16", "int4-b32", "int8-b32-acc1"])
    ap.add_argument("--runs", type=int, default=30)
    a = ap.parse_args()
    for kind in a.kinds:
        block = int(kind.split("-b")[1].split("-")[0]) if "-b" in kind else 32
        acc = 1 if "acc1" in kind else 4
        model, nbytes = build(kind.split("-acc")[0], block=block, acc=acc)
        feeds = {f"x{K}": np.random.default_rng(1).standard_normal((1, K)).astype(np.float32) for K in (1024, 2048, 3072)}
        row = []
        for t in a.threads:
            so = ort.SessionOptions(); so.intra_op_num_threads = t
            so.add_session_config_entry("session.intra_op.allow_spinning", "1")
            s = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
            for _ in range(3):
                s.run(None, feeds)
            t0 = time.perf_counter()
            for _ in range(a.runs):
                s.run(None, feeds)
            dt = (time.perf_counter() - t0) / a.runs
            row.append(f"{t}T {dt * 1000:6.2f} ms {nbytes / dt / 1e9:5.1f} GB/s")
        print(f"{kind:14s} {nbytes / 1e6:6.0f} MB | " + " | ".join(row), flush=True)


if __name__ == "__main__":
    main()
