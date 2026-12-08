"""Unrolls the per-step code predictor into one "frame" graph: all 15 codebook steps and their sampling in one Run.

    python tools/export/build_cp_frame.py --dir models/qwen3-tts-0.6b-cv/int8 [--heads-bits 8]

The per-step graph (code_predictor.onnx, any precision) is copied 15 times. Every copy shares the weight
initializers, so the file stays the size of the per-step graph plus the 15 heads. KV caches become internal
tensors with static lengths: step j reads past length j+1 and writes j+2 (GroupQueryAttention in concat mode).
seqlens_k / total_sequence_length become constants, so nothing in the graph depends on host-side values.

Sampling inside the graph is the same as Sampler.SampleSubtalker (temperature -> top-k -> multinomial):
    p = softmax(topk(logits * inv_temperature, k)); code = idx[first i with cumsum(p)_i > r_j]
with r_j ~ U[0,1) from the host (input `rand`). r_j = 0 picks the top-1 logit, so rand = 0 is greedy.

Inputs:  inputs_embeds [1,2,H] f32 (talker hidden, embedding of code 0), rand [15] f32, inv_temperature [1] f32
Outputs: codes [15] f32 (codebooks 1..15, integral values; float keeps WebGPU off its CPU int64 fallbacks), embed_sum [1,H] f32 (sum of their codec embeddings, for the talker)

Why: per frame the engine used to make 15 Runs, each with a host round trip for sampling. On WebGPU each
round trip costs milliseconds (and its graph capture breaks on GQA's CPU-side length inputs); on CUDA and CPU
the per-Run overhead and the 15 synchronizations go away too.
"""
import argparse
import json
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

MS = "com.microsoft"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="precision folder with code_predictor.onnx")
    ap.add_argument("--out", default="cp_frame.onnx")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--heads-bits", type=int, default=0, help="quantize the 15 heads to MatMulNBits (8 or 4); 0 keeps them float")
    ap.add_argument("--heads-block", type=int, default=32)
    ap.add_argument("--kv", choices=["concat", "static"], default="concat",
                    help="static: every step attends over one capacity-17 cache per layer (graph input kv.*, every present a "
                         "graph output); the caller binds input and outputs to the same buffer, so GQA updates it in place "
                         "(WebGPU graph capture needs that shared buffer)")
    ap.add_argument("--step0-past", choices=["empty", "none"], default="none",
                    help="step 0 past KV: omitted (none) or a [1,kv,0,hd] tensor (empty); CUDA GQA mishandles empty")
    ap.add_argument("--attn", choices=["gqa", "explicit"], default="gqa",
                    help="explicit: replace GroupQueryAttention with MatMul/Softmax over in-graph KV tensors. Every step's "
                         "positions are static, so RoPE (and the 1/sqrt(d) scale) becomes a constant 128x128 matrix per "
                         "position. For GPUs where GQA's decode path is slow (CUDA on Turing: ~44 us per call)")
    a = ap.parse_args()

    cfg = json.load(open(os.path.join(a.dir, "qwen3_tts_onnx.json"), encoding="utf-8"))
    G = cfg["num_code_groups"]; H = cfg["hidden_size"]; cp = cfg["code_predictor"]
    V = cp["vocab_size"]; L = cp["layers"]; nkv = cp["kv_heads"]; hd = cp["head_dim"]
    steps = G - 1
    t = onnx.load(os.path.join(a.dir, "code_predictor.onnx"), load_external_data=True)
    tg = t.graph
    init_names = {i.name for i in tg.initializer}
    in_names = [i.name for i in tg.input]
    kv_type = next(i.type.tensor_type.elem_type for i in tg.input if i.name.startswith("past_key_values"))
    fp16 = kv_type == TensorProto.FLOAT16
    head_input = "lm_head_weight" in in_names
    # the head weight tensor of the per-step graph: an input, or the output of Gather(lm_heads.weight, head_index)
    gather = next((n for n in tg.node if n.op_type == "Gather" and n.input[0] == "lm_heads.weight"), None)
    head_tensor = "lm_head_weight" if head_input else gather.output[0]

    nodes, inits = [], list(tg.initializer)

    def const(name, arr):
        inits.append(numpy_helper.from_array(arr, name))
        return name

    def node(op, ins, outs, name, domain="", **kw):
        nodes.append(helper.make_node(op, ins, outs, name=name, domain=domain, **kw))
        return outs[0]

    # --- the 15 heads as initializers (from the app-side head file or the gather table) ---
    head_file = os.path.join(a.dir, f"cp_lm_heads.{'f16' if fp16 else 'f32'}.bin")
    heads = np.fromfile(head_file, dtype=np.float16 if fp16 else np.float32).reshape(steps, H, V)
    if not head_input:
        inits[:] = [i for i in inits if i.name != "lm_heads.weight"]

    # --- codec embedding tables of codebooks 1..15 (fp16, rows gathered by code) ---
    emb = np.fromfile(os.path.join(a.dir, "cp_codec_embed.f16.bin"), dtype=np.float16).reshape(steps, V, H)
    for j in range(steps):
        const(f"cp_embed.{j}", emb[j])
    empty_kv = const("empty_kv", np.zeros((1, nkv, 0, hd), dtype=np.float16 if fp16 else np.float32))
    k_const = const("top_k", np.array([a.top_k], dtype=np.int64))
    axis_last = const("axis_last", np.array(-1, dtype=np.int64))
    r_hi = const("rand_max", np.array([0.9999999], dtype=np.float32))
    c0 = const("c0", np.array([0], np.int64)); km1 = const("km1", np.array([a.top_k - 1], np.int64)); ax1 = const("ax_m1", np.array([-1], np.int64))
    axis_last_1d = ax1
    two = const("two", np.array([[2.0]], np.float32)); zero = const("zero", np.array([[0.0]], np.float32))

    rand = "rand_clamped"
    node("Min", ["rand", r_hi], [rand], "rand/clamp")

    x = "inputs_embeds"
    codes, embs = [], []
    cap = steps + 2                         # 2 prompt tokens + 15 codes (positions 0..16)
    static = a.kv == "static"
    explicit = a.attn == "explicit"
    if explicit and static:
        raise SystemExit("--attn explicit keeps the KV inside the graph; it does not combine with --kv static")
    fdt = np.float16 if fp16 else np.float32
    kv_state = {}                           # layer -> (K^T [kv, hd, T], V [kv, T, hd]) tensor names
    if explicit:
        cs = {i.name: numpy_helper.to_array(i) for i in tg.initializer if i.name in ("cos_cache", "sin_cache")}
        cos_c, sin_c = cs["cos_cache"].astype(np.float64), cs["sin_cache"].astype(np.float64)
        half = hd // 2

        def rope_matrix(pos, scale=1.0):
            """y = x @ R: rotate-half RoPE at position pos (rotary_interleaved=0), times scale."""
            R = np.zeros((hd, hd))
            c, s = cos_c[pos], sin_c[pos]
            for i in range(half):
                R[i, i] = c[i]; R[i + half, i] = -s[i]
                R[i + half, i + half] = c[i]; R[i, i + half] = s[i]
            return (R * scale).astype(fdt)

        def explicit_attention(n, p, i, P, S, nm):
            """GroupQueryAttention(q, k, v, past...) of layer i at positions P..P+S-1, as plain ops."""
            nh = next(at.i for at in n.attribute if at.name == "num_heads")
            sc = next((at.f for at in n.attribute if at.name == "scale"), 1.0 / np.sqrt(hd))
            g = nh // nkv
            q, k, v = nm(n.input[0]), nm(n.input[1]), nm(n.input[2])
            pre = p + n.name + "/x"
            if S == 1:
                rq = const_once(f"rope_q.{P}", rope_matrix(P, sc))
                rk = const_once(f"rope_k.{P}", rope_matrix(P))
                qh = node("Reshape", [q, const_once("shape_q1", np.array([nkv, g, hd], np.int64))], [pre + "qh"], pre + "qh")
                qr = node("MatMul", [qh, rq], [pre + "qr"], pre + "qr")
                kh = node("Reshape", [k, const_once("shape_k1", np.array([nkv, 1, hd], np.int64))], [pre + "kh"], pre + "kh")
                kr = node("MatMul", [kh, rk], [pre + "kr"], pre + "kr")
                kt = node("Reshape", [kr, const_once("shape_kt1", np.array([nkv, hd, 1], np.int64))], [pre + "kt"], pre + "kt")
                vh = node("Reshape", [v, const_once("shape_k1", np.array([nkv, 1, hd], np.int64))], [pre + "vh"], pre + "vh")
                kt_prev, v_prev = kv_state[i]
                kt = node("Concat", [kt_prev, kt], [pre + "Kt"], pre + "Kt", axis=2)
                vv = node("Concat", [v_prev, vh], [pre + "V"], pre + "V", axis=1)
                kv_state[i] = (kt, vv)
                s_ = node("MatMul", [qr, kt], [pre + "scores"], pre + "scores")                      # [kv, g, T]
                pr = node("Softmax", [s_], [pre + "probs"], pre + "softmax", axis=-1)
                o = node("MatMul", [pr, vv], [pre + "o"], pre + "o")                                  # [kv, g, hd]
                node("Reshape", [o, const_once("shape_o1", np.array([1, 1, nh * hd], np.int64))], [nm(n.output[0])], pre + "out")
            else:
                # step 0: two tokens at positions 0 and 1, causal
                rq = const_once("rope_q.01", np.stack([rope_matrix(P + t, sc) for t in range(S)]))
                rk = const_once("rope_k.01", np.stack([rope_matrix(P + t) for t in range(S)]))
                qh = node("Reshape", [q, const_once("shape_q2", np.array([S, nh, hd], np.int64))], [pre + "qh"], pre + "qh")
                qr = node("MatMul", [qh, rq], [pre + "qr"], pre + "qr")                               # [S, nh, hd]
                q4 = node("Reshape", [qr, const_once("shape_q2b", np.array([S, nkv, g, hd], np.int64))], [pre + "q4"], pre + "q4")
                qt = node("Transpose", [q4], [pre + "qt"], pre + "qt", perm=[1, 0, 2, 3])            # [kv, S, g, hd]
                qf = node("Reshape", [qt, const_once("shape_q2c", np.array([nkv, S * g, hd], np.int64))], [pre + "qf"], pre + "qf")
                kh = node("Reshape", [k, const_once("shape_k2", np.array([S, nkv, hd], np.int64))], [pre + "kh"], pre + "kh")
                kr = node("MatMul", [kh, rk], [pre + "kr"], pre + "kr")                               # [S, kv, hd]
                kt = node("Transpose", [kr], [pre + "Kt"], pre + "Kt", perm=[1, 2, 0])               # [kv, hd, S]
                vh = node("Reshape", [v, const_once("shape_k2", np.array([S, nkv, hd], np.int64))], [pre + "vh"], pre + "vh")
                vv = node("Transpose", [vh], [pre + "V"], pre + "V", perm=[1, 0, 2])                 # [kv, S, hd]
                kv_state[i] = (kt, vv)
                mask = np.zeros((S * g, S), fdt)
                for t in range(S):
                    mask[t * g:(t + 1) * g, t + 1:] = -30000.0
                s_ = node("MatMul", [qf, kt], [pre + "scores0"], pre + "scores")
                s_ = node("Add", [s_, const_once("causal_mask", mask)], [pre + "scores"], pre + "mask")
                pr = node("Softmax", [s_], [pre + "probs"], pre + "softmax", axis=-1)
                o = node("MatMul", [pr, vv], [pre + "o"], pre + "o")                                  # [kv, S*g, hd]
                o = node("Reshape", [o, const_once("shape_o2a", np.array([nkv, S, g, hd], np.int64))], [pre + "o4"], pre + "o4")
                o = node("Transpose", [o], [pre + "ot"], pre + "ot", perm=[1, 0, 2, 3])              # [S, kv, g, hd]
                node("Reshape", [o, const_once("shape_o2", np.array([1, S, nh * hd], np.int64))], [nm(n.output[0])], pre + "out")

    done_consts = set()

    def const_once(name, arr):
        if name not in done_consts:
            const(name, arr)
            done_consts.add(name)
        return name
    for j in range(steps):
        P, S = (0, 2) if j == 0 else (j + 1, 1)
        p = f"s{j}/"
        rename = {"inputs_embeds": x}
        for i in range(L):
            first = empty_kv if a.step0_past == "empty" else ""
            for kind in ("key", "value"):
                if static and j == 0:
                    # One capacity-17 buffer per layer and kind, owned by the caller: graph input kv.{i}.{kind}, and
                    # every step's present is a graph output bound (IOBinding) to that same buffer. GQA then sees
                    # past == present by pointer and updates the cache in place, which WebGPU graph capture demands.
                    # (Relying on ORT's MayInplace does not work: the plugin WebGPU EP's planner never shares them.)
                    first = f"kv.{i}.{kind}"
                rename[f"past_key_values.{i}.{kind}"] = first if j == 0 else f"s{j - 1}/present.{i}.{kind}"
        rename["seqlens_k"] = const(p + "seqlens_k", np.array([P + S - 1], dtype=np.int32))
        total = cap if static else P + S
        rename["total_sequence_length"] = const(p + "total_sequence_length", np.array(total, dtype=np.int32))
        if not a.heads_bits:
            rename[head_tensor] = const(f"lm_head.{j}", heads[j])

        def nm(s):
            if s == "" or s in init_names:
                return s
            if s in rename:
                return rename[s]
            if s in ("cos_cache", "sin_cache"):
                return s
            return p + s

        for n in tg.node:
            if n is gather:
                continue
            if explicit and n.op_type == "GroupQueryAttention":
                layer = int(n.input[3].split(".")[1]) if n.input[3].startswith("past_key_values.") else int(n.name.split("/")[0][1:])
                explicit_attention(n, p, layer, P, S, nm)
                continue
            if a.heads_bits and head_tensor in n.input:
                # quantized head: MatMulNBits with this step's packed weights
                qb, qs = quantize_head(heads[j], a.heads_bits, a.heads_block)
                bname = const(f"lm_head.{j}.q", qb); sname = const(f"lm_head.{j}.scales", qs)
                nodes.append(helper.make_node("MatMulNBits", [nm(n.input[0]), bname, sname], [nm(o) for o in n.output],
                                              name=p + n.name, domain=MS, K=H, N=V, bits=a.heads_bits,
                                              block_size=a.heads_block, accuracy_level=4))
                continue
            c = onnx.NodeProto(); c.CopyFrom(n)
            c.name = p + n.name
            del c.input[:]; c.input.extend(nm(s) for s in n.input)
            del c.output[:]; c.output.extend(nm(s) for s in n.output)
            nodes.append(c)

        # --- sampling: temperature -> top-k -> softmax -> inverse CDF with rand[j] ---
        logits = p + "logits"
        scaled = node("Mul", [logits, "inv_temperature"], [p + "smp/scaled"], p + "smp/temp")
        vals, idx = p + "smp/vals", p + "smp/idx"
        nodes.append(helper.make_node("TopK", [scaled, k_const], [vals, idx], name=p + "smp/topk", axis=-1, largest=1, sorted=1))
        prob = node("Softmax", [vals], [p + "smp/prob"], p + "smp/softmax", axis=-1)
        cdf = node("CumSum", [prob, axis_last], [p + "smp/cdf0"], p + "smp/cumsum")
        # last bin = 2: some code is always picked, whatever the rounding of the cumulative sum
        cdf = node("Concat", [node("Slice", [cdf, c0, km1, ax1], [p + "smp/cdf_head"], p + "smp/cdf_head"), two], [p + "smp/cdf"],
                   p + "smp/cdf", axis=-1)
        rj = node("Slice", ["rand_clamped", const(p + "smp/r0", np.array([j], np.int64)), const(p + "smp/r1", np.array([j + 1], np.int64))],
                  [p + "smp/r"], p + "smp/rand")
        hit = node("Cast", [node("Less", [rj, cdf], [p + "smp/hit_b"], p + "smp/less")], [p + "smp/hit"], p + "smp/cast", to=TensorProto.FLOAT)
        # first bin with cdf > r, as a one-hot: hit is 0..0 1..1, so hit[i] - hit[i-1]; then code = sum(onehot * index).
        # All float math (indices < 2^24 are exact): no int64 Gather/ArgMax, which WebGPU runs on the CPU.
        prev = node("Concat", [zero, node("Slice", [hit, c0, km1, ax1], [p + "smp/hit_head"], p + "smp/hit_head")], [p + "smp/prev"],
                    p + "smp/prev", axis=-1)
        first = node("Sub", [hit, prev], [p + "smp/onehot"], p + "smp/onehot")
        idxf = node("Cast", [idx], [p + "smp/idxf"], p + "smp/idxf", to=TensorProto.FLOAT)
        code_f = node("ReduceSum", [node("Mul", [first, idxf], [p + "smp/pick"], p + "smp/pick"), axis_last_1d], [p + "code_f"],
                      p + "smp/code", keepdims=1)                                                  # [1,1] float
        codes.append(code_f)
        code = node("Cast", [code_f], [p + "code"], p + "smp/code_i32", to=TensorProto.INT32)
        e = node("Gather", [f"cp_embed.{j}", code], [p + "emb16"], p + "emb/gather", axis=0)  # [1,1,H] fp16
        e = node("Cast", [e], [p + "emb"], p + "emb/cast", to=TensorProto.FLOAT)
        embs.append(e)
        x = e

    node("Concat", codes, ["codes_2d"], "codes/concat", axis=-1)
    node("Reshape", ["codes_2d", const("shape_codes", np.array([steps], np.int64))], ["codes"], "codes/flat")   # float codes
    # Concat + ReduceSum rather than a 15-input Sum, which WebGPU leaves on the CPU
    node("ReduceSum", [node("Concat", embs, ["embed_all"], "embed/concat", axis=1), const("axis1", np.array([1], np.int64))],
         ["embed_sum_3d"], "embed/sum", keepdims=1)
    node("Reshape", ["embed_sum_3d", const("shape_h", np.array([1, H], np.int64))], ["embed_sum"], "embed/flat")

    inputs = [helper.make_tensor_value_info("inputs_embeds", TensorProto.FLOAT, [1, 2, H]),
              helper.make_tensor_value_info("rand", TensorProto.FLOAT, [steps]),
              helper.make_tensor_value_info("inv_temperature", TensorProto.FLOAT, [1])]
    outputs = [helper.make_tensor_value_info("codes", TensorProto.FLOAT, [steps]),
               helper.make_tensor_value_info("embed_sum", TensorProto.FLOAT, [1, H])]
    if static:
        inputs += [helper.make_tensor_value_info(f"kv.{i}.{k}", kv_type, [1, nkv, cap, hd])
                   for i in range(L) for k in ("key", "value")]
        outputs += [helper.make_tensor_value_info(f"s{j}/present.{i}.{k}", kv_type, [1, nkv, cap, hd])
                    for j in range(steps) for i in range(L) for k in ("key", "value")]
    g = helper.make_graph(nodes, "qwen3_tts_cp_frame", inputs, outputs, inits)
    m = helper.make_model(g, opset_imports=list(t.opset_import), producer_name="qwen3-tts-onnx-builder")
    m.ir_version = t.ir_version
    out = os.path.join(a.dir, a.out)
    if os.path.exists(out + ".data"):
        os.remove(out + ".data")
    onnx.save_model(m, out, save_as_external_data=True, all_tensors_to_one_file=True,
                    location=os.path.basename(out) + ".data", size_threshold=1024)
    print(f"{out}: {len(nodes)} nodes, {len(inits)} initializers, top-k {a.top_k}, heads {'int%d' % a.heads_bits if a.heads_bits else 'float'}")


def quantize_head(w, bits, block):
    """Symmetric RTN MatMulNBits packing of a [K,N] weight: B [N, K/block, block*bits/8] uint8, scales [N*K/block]."""
    K, N = w.shape
    wt = w.astype(np.float32).T.reshape(N, K // block, block)
    qmax = 2 ** (bits - 1) - 1
    scale = np.abs(wt).max(-1) / qmax
    scale[scale == 0] = 1
    q = np.clip(np.round(wt / scale[..., None]), -qmax - 1, qmax).astype(np.int32) + 2 ** (bits - 1)  # zero point 2^(b-1)
    if bits == 8:
        packed = q.astype(np.uint8)
    else:
        q = q.astype(np.uint8)
        packed = (q[..., 0::2] | (q[..., 1::2] << 4)).astype(np.uint8)
    return packed, scale.astype(np.float32 if w.dtype == np.float32 else np.float16).reshape(-1)


if __name__ == "__main__":
    main()
