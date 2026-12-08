"""Talker graph without GroupQueryAttention, for CUDA (plan item #18).

ORT's CUDA GroupQueryAttention on Turing (sm75, no flash attention) costs time in proportion to the KV buffer's
capacity: one query row per head gives the kernel almost no parallelism over the keys. This rewrites every GQA
node of an existing talker.onnx into plain ops that cuBLAS parallelizes over the keys:

    q, k  -> RotaryEmbedding (com.microsoft, position_ids)
    k, v  -> ScatterND into the cache at position_ids (cache input and output bound to the same buffer)
    q [nkv, S*g, hd] x K^T -> FusedMatMul(transB, alpha=scale) -> + attn_bias -> Softmax -> MatMul V

The cache layout [1, nkv, capacity, hd] is unchanged, so the runner's buckets and row moves still apply.
New inputs replace seqlens_k / total_sequence_length:
    position_ids int64 [1, S]          positions of the S new tokens
    attn_bias    fp16  [S, capacity]   0 where a query may attend, -inf elsewhere (causal + unused tail)

The weights are not copied: the new file points at the same talker.onnx.data.
"""
import argparse, os
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

MS = "com.microsoft"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="precision folder with talker.onnx (fp16 compute)")
    ap.add_argument("--out", default="talker_explicit.onnx")
    ap.add_argument("--chunk", type=int, default=128, help="split the AV product into key chunks of this size (0: one MatMul; 128: 9.1 -> 6.1 ms per step at capacity 2048)")
    a = ap.parse_args()
    m = onnx.load(os.path.join(a.dir, "talker.onnx"), load_external_data=False)
    g = m.graph
    gqa = [n for n in g.node if n.op_type == "GroupQueryAttention"]
    at = {x.name: helper.get_attribute_value(x) for x in gqa[0].attribute}
    nh, nkv, scale = at["num_heads"], at["kv_num_heads"], at["scale"]
    hd = [d.dim_value for d in next(i for i in g.input if i.name == "past_key_values.0.key").type.tensor_type.shape.dim][3]
    grp = nh // nkv
    T = next(i for i in g.input if i.name == "past_key_values.0.key").type.tensor_type.elem_type

    nodes, inits = [], []
    def c64(name, vals):
        inits.append(numpy_helper.from_array(np.array(vals, np.int64), name)); return name
    def node(op, ins, name, domain="", outs=None, **kw):
        outs = outs or [name + "/out0"]
        nodes.append(helper.make_node(op, ins, outs, name=name, domain=domain, **kw)); return outs[0]

    # shared by all layers: scatter indices [1, nkv, S, 3] = (0, kv head, position) and the [S*g, C] bias
    p4 = node("Reshape", ["position_ids", c64("x/shape_p4", [1, 1, -1, 1])], "x/pos4")
    zero = node("Mul", [p4, c64("x/zero", [0])], "x/pos_zero")                                   # [1,1,S,1]
    pb = node("Add", [p4, c64("x/kv_zero", np.zeros((1, nkv, 1, 1)))], "x/pos_b")                # [1,nkv,S,1]
    hb = node("Add", [zero, c64("x/kv_ar", np.arange(nkv).reshape(1, nkv, 1, 1))], "x/head_b")   # [1,nkv,S,1]
    zb = node("Mul", [pb, "x/zero"], "x/zero_b")
    idx = node("Concat", [zb, hb, pb], "x/scatter_idx", axis=-1)                                 # [1,nkv,S,3]
    bias = node("Unsqueeze", ["attn_bias", c64("x/ax1", [1])], "x/bias3")                        # [S,1,C]
    bias = node("Expand", [bias, c64("x/grp", [1, grp, 1])], "x/bias_g")                         # [S,g,C]
    bias = node("Flatten", [bias], "x/bias_flat", axis=2)                                        # [S*g,C]
    c64("x/sh_k3", [-1, nkv, hd]); c64("x/sh_k4", [1, nkv, -1, hd]); c64("x/sh_q4", [-1, nkv, grp, hd])
    c64("x/sh_nkv", [nkv, -1, hd]); c64("x/sh_o4", [nkv, -1, grp, hd]); c64("x/sh_out", [1, -1, nh * hd])
    if a.chunk:
        c64("x/sh_p4", [nkv, 0, -1, a.chunk]); c64("x/sh_v4", [nkv, -1, a.chunk, hd])
    out_nodes = list(nodes)
    for n in g.node:
        if n.op_type != "GroupQueryAttention":
            out_nodes.append(n); continue
        i = n.name.split("/")[0]                     # "L<i>"
        q, k, v, pk, pv = n.input[:5]
        cos, sin = n.input[7], n.input[8]
        attn_out, present_k, present_v = n.output
        nodes.clear()
        qr = node("RotaryEmbedding", [q, "position_ids", cos, sin], f"{i}/q_rope", MS, num_heads=nh, interleaved=0)
        kr = node("RotaryEmbedding", [k, "position_ids", cos, sin], f"{i}/k_rope", MS, num_heads=nkv, interleaved=0)
        for src, past, present, nm in ((kr, pk, present_k, "k"), (v, pv, present_v, "v")):
            u = node("Reshape", [src, "x/sh_k3"], f"{i}/{nm}_s")                                  # [S,nkv,hd]
            u = node("Transpose", [u], f"{i}/{nm}_t", perm=[1, 0, 2])                            # [nkv,S,hd]
            u = node("Reshape", [u, "x/sh_k4"], f"{i}/{nm}_u")                                   # [1,nkv,S,hd]
            node("ScatterND", [past, idx, u], f"{i}/{nm}_scatter", outs=[present])
        qh = node("Reshape", [qr, "x/sh_q4"], f"{i}/q_s")                                        # [S,nkv,g,hd]
        qh = node("Transpose", [qh], f"{i}/q_t", perm=[1, 0, 2, 3])                              # [nkv,S,g,hd]
        qh = node("Reshape", [qh, "x/sh_nkv"], f"{i}/q_g")                                       # [nkv,S*g,hd]
        kc = node("Reshape", [present_k, "x/sh_nkv"], f"{i}/k_c")                                # [nkv,C,hd]
        vc = node("Reshape", [present_v, "x/sh_nkv"], f"{i}/v_c")
        s = node("FusedMatMul", [qh, kc], f"{i}/scores", MS, transB=1, alpha=float(scale))       # [nkv,S*g,C]
        s = node("Add", [s, bias], f"{i}/masked")
        pr = node("Softmax", [s], f"{i}/probs", axis=-1)
        if a.chunk:
            # split-K by hand: a [S*g x C] x [C x hd] GEMM has a tiny output and a long reduction, which cuBLAS
            # runs on a handful of thread blocks. Chunks of the keys become batch entries, then a ReduceSum.
            pc = node("Reshape", [pr, "x/sh_p4"], f"{i}/p_c")                                    # [nkv,S*g,nc,ck]
            pc = node("Transpose", [pc], f"{i}/p_t", perm=[0, 2, 1, 3])                         # [nkv,nc,S*g,ck]
            vk = node("Reshape", [vc, "x/sh_v4"], f"{i}/v_k")                                    # [nkv,nc,ck,hd]
            o = node("MatMul", [pc, vk], f"{i}/av_part")                                         # [nkv,nc,S*g,hd]
            o = node("ReduceSum", [o, "x/ax1"], f"{i}/av", keepdims=0)                           # [nkv,S*g,hd]
        else:
            o = node("MatMul", [pr, vc], f"{i}/av")                                              # [nkv,S*g,hd]
        o = node("Reshape", [o, "x/sh_o4"], f"{i}/o_s")                                          # [nkv,S,g,hd]
        o = node("Transpose", [o], f"{i}/o_t", perm=[1, 0, 2, 3])                                # [S,nkv,g,hd]
        node("Reshape", [o, "x/sh_out"], f"{i}/o_flat", outs=[attn_out])                         # [1,S,nh*hd]
        out_nodes.extend(nodes)
    del g.node[:]
    g.node.extend(out_nodes)

    keep = [x for x in g.input if x.name not in ("seqlens_k", "total_sequence_length")]
    del g.input[:]
    g.input.extend(keep)
    g.input.append(helper.make_tensor_value_info("position_ids", TensorProto.INT64, [1, "seq"]))
    g.input.append(helper.make_tensor_value_info("attn_bias", T, ["seq", "total_seq"]))
    g.initializer.extend(inits)
    # external weights: point at the original data file
    out = os.path.join(a.dir, a.out)
    onnx.save_model(m, out)
    print(f"{out}: {sum(1 for x in g.node if x.op_type == 'ScatterND')} scatters, nh {nh} nkv {nkv} hd {hd}")


if __name__ == "__main__":
    main()
