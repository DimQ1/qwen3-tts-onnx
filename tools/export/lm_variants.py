"""Ablation copies of an LM graph for GPU timing (`qwen3tts bench-graph`): which non-matmul nodes cost what.

    python tools/export/lm_variants.py --src models/qwen3-tts-0.6b-cv/int8-fp16/talker.onnx --dst models/exp/opbench

Writes <name>-base.onnx, <name>-noattn.onnx (GroupQueryAttention -> Identity of q, no KV outputs) and
<name>-noqk.onnx (noattn plus q/k RMSNorm -> Identity). The outputs are wrong; only the timing matters.
"""
import argparse
import copy
import os

import onnx
from onnx import helper


def strip(m, qk):
    g = m.graph
    keep_out = [o for o in g.output if not o.name.startswith("present")]
    del g.output[:]
    g.output.extend(keep_out)
    nodes = []
    for n in g.node:
        if n.op_type == "GroupQueryAttention":
            nodes.append(helper.make_node("Identity", [n.input[0]], [n.output[0]], name=n.name))
        elif qk and n.op_type == "RMSNormalization" and ("q_norm" in n.name or "k_norm" in n.name):
            nodes.append(helper.make_node("Identity", [n.input[0]], [n.output[0]], name=n.name))
        else:
            nodes.append(n)
    del g.node[:]
    g.node.extend(nodes)
    used = {i for n in g.node for i in n.input}
    keep_in = [i for i in g.input if i.name in used]
    del g.input[:]
    g.input.extend(keep_in)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", default="models/exp/opbench")
    a = ap.parse_args()
    name = os.path.splitext(os.path.basename(a.src))[0]
    m = onnx.load(a.src)
    for tag, mk in [("base", lambda x: x), ("noattn", lambda x: strip(x, False)), ("noqk", lambda x: strip(x, True))]:
        v = mk(copy.deepcopy(m))
        out = os.path.join(a.dst, f"{name}-{tag}.onnx")
        onnx.save(v, out, save_as_external_data=True, location=os.path.basename(out) + ".data", all_tensors_to_one_file=True)
        print(out)


if __name__ == "__main__":
    main()
