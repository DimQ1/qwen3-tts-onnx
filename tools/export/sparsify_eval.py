"""Activation-sparsity experiment (TEAL-style): how many weight rows could a decoder step skip?

For an M = 1 MatMul y = x·W (W stored [K, N], row j belongs to input channel j), every input channel whose value
is zero makes row j of W unnecessary: a custom kernel can skip reading it. This script copies the fp32 talker and
code predictor and, in front of every linear layer, keeps only the largest-|x| (1 - s)·K channels of each token
(TopK threshold + Where), zeroing the rest. tools/export/quant_eval.py then measures the error against fp32.

  python sparsify_eval.py --src models/qwen3-tts-0.6b-cv/fp32 --dst models/exp/sp50 --qkv 0.5 --o 0.5 --gu 0.5 --down 0.5
"""
import argparse, os, shutil
import numpy as np
import onnx
from onnx import helper, numpy_helper

KINDS = {"qkv_proj": "qkv", "o_proj": "o", "gate_up_proj": "gu", "down_proj": "down"}


def sparsify(src, dst, sparsity):
    m = onnx.load(src, load_external_data=True)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    new_nodes, extra = [], []
    consts = {}

    def const(name, arr):
        if name not in consts:
            extra.append(numpy_helper.from_array(arr, name)); consts[name] = name
        return name

    axis = const("sp/axis", np.array([-1], np.int64))
    last = const("sp/last", np.array([-1], np.int64)); end = const("sp/end", np.array([2**62], np.int64))
    zero = const("sp/zero", np.array(0.0, np.float32))
    n_sparse = 0
    for n in g.node:
        kind = next((v for k, v in KINDS.items() if f"/{k}/" in n.name), None)
        if n.op_type == "MatMul" and kind and n.input[1] in inits and sparsity[kind] > 0:
            K = inits[n.input[1]].dims[0]
            keep = max(1, int(round((1 - sparsity[kind]) * K)))
            x = n.input[0]; p = n.name + "/sp/"
            new_nodes += [
                helper.make_node("Abs", [x], [p + "abs"], name=p + "abs"),
                helper.make_node("TopK", [p + "abs", const(f"sp/k{keep}", np.array([keep], np.int64))],
                                 [p + "topv", p + "topi"], name=p + "topk", axis=-1),
                helper.make_node("Slice", [p + "topv", last, end, axis], [p + "thr"], name=p + "thr"),
                helper.make_node("GreaterOrEqual", [p + "abs", p + "thr"], [p + "mask"], name=p + "mask"),
                helper.make_node("Where", [p + "mask", x, zero], [p + "x"], name=p + "where"),
            ]
            n.input[0] = p + "x"
            n_sparse += 1
        new_nodes.append(n)
    del g.node[:]
    g.node.extend(new_nodes)
    g.initializer.extend(extra)
    onnx.save(m, dst, save_as_external_data=True, all_tensors_to_one_file=True, location=os.path.basename(dst) + ".data")
    return n_sparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    for k in ("qkv", "o", "gu", "down"):
        ap.add_argument(f"--{k}", type=float, default=0.0, help=f"fraction of {k} input channels zeroed per token")
    ap.add_argument("--cp-only", action="store_true", help="sparsify only the code predictor")
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    sp = {"qkv": a.qkv, "o": a.o, "gu": a.gu, "down": a.down}
    for f in os.listdir(a.src):
        if not f.endswith((".onnx", ".onnx.data")):
            shutil.copy2(os.path.join(a.src, f), a.dst)
    for name in ("talker.onnx", "code_predictor.onnx"):
        if a.cp_only and name == "talker.onnx":
            src_m = onnx.load(os.path.join(a.src, name), load_external_data=True)
            onnx.save(src_m, os.path.join(a.dst, name), save_as_external_data=True, all_tensors_to_one_file=True,
                      location=name + ".data")
            continue
        n = sparsify(os.path.join(a.src, name), os.path.join(a.dst, name), sp)
        print(f"{name}: {n} MatMuls sparsified {sp}")


if __name__ == "__main__":
    main()
