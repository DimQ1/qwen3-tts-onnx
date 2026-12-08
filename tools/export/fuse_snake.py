"""Fuse the vocoder's SnakeBeta activations into one custom CPU op (qwen3tts.Snake, implemented in C#).

    python tools/export/fuse_snake.py --src models/codec-12hz/codec_post_stream.onnx

SnakeBeta is exported as five ops: y = x + inv_beta * sin(exp_alpha * x) ** 2  (Mul, Sin, Pow, Mul, Add), with
exp_alpha and inv_beta [1, C, 1] initializers. ORT runs them as five passes over the tensor, and its Sin is scalar
(~2 ns per element): together ~25 % of the vocoder's CPU time. The fused op does one vectorized pass.
Writes <src>_snake.onnx next to the source; the engine uses it on the CPU EP when present
(src/Qwen3Tts.Onnx/CustomOps.cs registers the op).
"""
import argparse
import collections
import os

import onnx
from onnx import helper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst")
    a = ap.parse_args()
    dst = a.dst or a.src.replace(".onnx", "_snake.onnx")
    m = onnx.load(a.src, load_external_data=True)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    prod = {o: n for n in g.node for o in n.output}
    cons = collections.defaultdict(list)
    for n in g.node:
        for i in n.input:
            cons[i].append(n)

    def only(t, op):
        c = cons[t]
        return c[0] if len(c) == 1 and c[0].op_type == op else None

    def other(n, t):
        return n.input[1] if n.input[0] == t else n.input[0]

    drop, add = set(), {}
    for s in [n for n in g.node if n.op_type == "Sin"]:
        mul_a = prod.get(s.input[0])
        if mul_a is None or mul_a.op_type != "Mul":
            continue
        alpha = next((i for i in mul_a.input if i in inits), None)
        if alpha is None:
            continue
        x = other(mul_a, alpha)
        pw = only(s.output[0], "Pow")
        if pw is None or pw.input[1] not in inits or onnx.numpy_helper.to_array(inits[pw.input[1]]).item() != 2:
            continue
        mul_b = only(pw.output[0], "Mul")
        if mul_b is None:
            continue
        beta = other(mul_b, pw.output[0])
        if beta not in inits:
            continue
        ad = only(mul_b.output[0], "Add")
        if ad is None or other(ad, mul_b.output[0]) != x or len(cons[mul_a.output[0]]) != 1:
            continue
        drop.update(id(n) for n in (mul_a, s, pw, mul_b, ad))
        add[id(mul_a)] = helper.make_node("Snake", [x, alpha, beta], [ad.output[0]], domain="qwen3tts", name=s.name + "_snake")
    nodes = []
    for n in g.node:
        if id(n) in add:
            nodes.append(add[id(n)])
        elif id(n) not in drop:
            nodes.append(n)
    del g.node[:]
    g.node.extend(nodes)
    m.opset_import.append(helper.make_opsetid("qwen3tts", 1))
    onnx.save(m, dst)
    print(f"{dst}: {len(add)} Snake ops fused, {len(nodes)} nodes")


if __name__ == "__main__":
    main()
