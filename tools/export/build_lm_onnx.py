"""Builds optimized ONNX graphs for the Qwen3-TTS talker and code predictor directly from safetensors.

Instead of tracing the HF module (which produces hundreds of small ops for mRoPE/masks/DynamicCache), the graph
is written by hand with the fused ONNX Runtime operators that CPU, CUDA and WebGPU execution providers all implement:

  * GroupQueryAttention (com.microsoft) - KV cache in/out, causal mask and RoPE (do_rotary) inside one kernel,
    supports a shared past/present buffer (in-place KV append on GPU).
  * SimplifiedLayerNormalization / SkipSimplifiedLayerNormalization - RMSNorm with the residual add fused in.
  * MatMul with fused QKV and gate/up weights; MatMulNBits (int4/int8) is produced afterwards by quantize_lm.py.

Qwen3-TTS uses interleaved mRoPE in the talker, but in TTS all three position streams (t/h/w) are identical,
which makes it exactly equal to ordinary 1-D RoPE (rotate_half, theta=1e6) - so GQA's built-in rotary is exact.

Outputs (per graph):
  talker.onnx          inputs_embeds[1,S,H] + KV -> logits[1,V] (last token), hidden[1,H] (last token, post-norm)
  code_predictor.onnx  inputs_embeds[1,S,H] + KV + head_index -> logits[1,2048] (last token, lm_head[head_index])
Embedding tables are exported as raw fp16 binaries (the text table is pre-projected through text_projection,
so the 2048->H MLP never runs at inference time).
"""
import argparse, json, os, shutil
import numpy as np
import torch
import onnx
from onnx import helper, numpy_helper, TensorProto
from safetensors import safe_open

MS = "com.microsoft"


class GraphBuilder:
    def __init__(self, name, dtype):
        self.name = name
        self.np_dtype = np.float16 if dtype == "fp16" else np.float32
        self.onnx_dtype = TensorProto.FLOAT16 if dtype == "fp16" else TensorProto.FLOAT
        self.nodes, self.inits, self.inputs, self.outputs = [], [], [], []
        self._n = 0

    def uid(self, p):
        self._n += 1
        return f"{p}_{self._n}"

    def init(self, name, arr, keep_dtype=False):
        if not keep_dtype and arr.dtype in (np.float32, np.float16):
            arr = arr.astype(self.np_dtype)
        self.inits.append(numpy_helper.from_array(np.ascontiguousarray(arr), name))
        return name

    def const_i64(self, vals, name=None):
        return self.init(name or self.uid("c"), np.array(vals, dtype=np.int64), keep_dtype=True)

    def node(self, op, ins, n_out=1, domain="", name=None, outs=None, **attrs):
        name = name or self.uid(op)
        outs = outs or [f"{name}/out{i}" for i in range(n_out)]
        self.nodes.append(helper.make_node(op, ins, outs, name=name, domain=domain, **attrs))
        return outs[0] if n_out == 1 else outs

    def model(self, opset):
        g = helper.make_graph(self.nodes, self.name, self.inputs, self.outputs, self.inits)
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset), helper.make_opsetid(MS, 1)],
                              producer_name="qwen3-tts-onnx-builder")
        m.ir_version = 10 if opset <= 22 else 11 if opset <= 24 else 12 if opset == 25 else 13
        return m


def load_weights(path, prefix):
    out = {}
    with safe_open(path, "pt") as f:
        for k in f.keys():
            if k.startswith(prefix):
                out[k[len(prefix):]] = f.get_tensor(k).float()
    return out


def rope_cache(head_dim, theta, max_pos):
    inv = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    t = np.arange(max_pos, dtype=np.float64)
    freqs = np.outer(t, inv)
    return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)


def smooth_scales(x_max, w_max, alpha):
    x = np.maximum(x_max, 1e-5); wm = np.maximum(w_max, 1e-5)
    return np.clip(x ** alpha / wm ** (1 - alpha), 1e-4, 1e4).astype(np.float32)


def apply_smoothing(w, stats, prefix, n_layers, nh, nkv, hd, alpha):
    """SmoothQuant, folded into the weights (exact in float): for every quantized MatMul input channel j,
    divide the activation by s_j where it is produced and multiply the MatMul weight row j by s_j, with
    s_j = max|x_j|^alpha / max|W_j|^(1-alpha). Int8 activation quantization (MatMulNBits accuracy_level 4)
    works per block of 32 channels, and Qwen3's single-channel "massive activations" (up to 1e5x the median at
    the down_proj input) otherwise zero out the rest of their block.
      qkv input   <- input_layernorm weight     | q/k/v_proj columns
      gate_up in  <- post_attention_layernorm   | gate/up_proj columns
      down input  <- up_proj rows               | down_proj columns
      o_proj in   <- v_proj rows (one s per KV channel, shared by its GQA query heads) | o_proj columns
    (torch layout: weight[out, in])."""
    grp = nh // nkv
    for i in range(n_layers):
        p = f"layers.{i}."
        st = lambda k: stats[f"{prefix}.{i}.{k}"]
        qkv = [p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"]
        s = torch.from_numpy(smooth_scales(st("qkv"), torch.cat([w[k] for k in qkv], 0).abs().amax(0).numpy(), alpha))
        w[p + "input_layernorm.weight"] = w[p + "input_layernorm.weight"] / s
        for k in qkv: w[k] = w[k] * s[None, :]
        gu = [p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"]
        s = torch.from_numpy(smooth_scales(st("gu"), torch.cat([w[k] for k in gu], 0).abs().amax(0).numpy(), alpha))
        w[p + "post_attention_layernorm.weight"] = w[p + "post_attention_layernorm.weight"] / s
        for k in gu: w[k] = w[k] * s[None, :]
        dk = p + "mlp.down_proj.weight"
        s = torch.from_numpy(smooth_scales(st("down"), w[dk].abs().amax(0).numpy(), alpha))
        w[p + "mlp.up_proj.weight"] = w[p + "mlp.up_proj.weight"] / s[:, None]
        w[dk] = w[dk] * s[None, :]
        ok = p + "self_attn.o_proj.weight"
        xo = st("o").reshape(nkv, grp, hd).max(1)
        wo = w[ok].abs().amax(0).numpy().reshape(nkv, grp, hd).max(1)
        s_kv = torch.from_numpy(smooth_scales(xo, wo, alpha).reshape(-1))                  # [nkv*hd]
        s_q = s_kv.reshape(nkv, 1, hd).expand(nkv, grp, hd).reshape(-1)                   # [nh*hd]
        vk = p + "self_attn.v_proj.weight"
        w[vk] = w[vk] / s_kv[:, None]
        w[ok] = w[ok] * s_q[None, :]


def build_decoder(name, w, cfg, n_layers, dtype, opset, head_kind, max_pos, proj=None, norm="std", head_mode="gather",
                  res_scale=1.0, mlp_scale=1.0, qk_norm="node"):
    """Qwen3 decoder stack. w: weights with keys 'layers.N...' and 'norm.weight'.

    fp16 range: Qwen3 has "massive activations" (single channels where gate*up reaches ~1.5e5 and the residual
    ~5e4), beyond or near the fp16 limit of 65504. GPU EPs really compute in fp16 (the CPU EP upcasts), so they
    overflow to inf/NaN. The fix is exact and costs nothing at run time, because the scales are folded into weights:
      * residual stream scaled by res_scale: embeddings, o_proj and down_proj are scaled and the RMSNorm eps by
        res_scale^2 (RMSNorm(a*x) with eps*a^2 equals RMSNorm(x) with eps), so every norm output is unchanged;
      * MLP product scaled by mlp_scale: up_proj rows are multiplied by it and down_proj divided by it.
    """
    H = cfg["hidden_size"]; nh = cfg["num_attention_heads"]; nkv = cfg["num_key_value_heads"]; hd = cfg["head_dim"]
    eps = cfg["rms_norm_eps"]
    res_eps = eps * res_scale * res_scale
    b = GraphBuilder(name, dtype)
    T = b.onnx_dtype
    in_dim = proj["weight"].shape[1] if proj is not None else H
    b.inputs.append(helper.make_tensor_value_info("inputs_embeds", TensorProto.FLOAT, [1, "seq", in_dim]))
    for i in range(n_layers):
        b.inputs.append(helper.make_tensor_value_info(f"past_key_values.{i}.key", T, [1, nkv, "past_seq", hd]))
        b.inputs.append(helper.make_tensor_value_info(f"past_key_values.{i}.value", T, [1, nkv, "past_seq", hd]))
    b.inputs.append(helper.make_tensor_value_info("seqlens_k", TensorProto.INT32, [1]))
    b.inputs.append(helper.make_tensor_value_info("total_sequence_length", TensorProto.INT32, []))
    if head_kind == "multi" and head_mode == "gather":
        b.inputs.append(helper.make_tensor_value_info("head_index", TensorProto.INT64, []))
    if head_kind == "multi" and head_mode == "input":  # the 15 heads live in the app; the selected one is bound per step
        b.inputs.append(helper.make_tensor_value_info("lm_head_weight", T, [H, cfg["vocab_size"]]))

    x = "inputs_embeds"
    if res_scale != 1.0 and proj is None:
        x = b.node("Mul", [x, b.init("res_scale", np.array(res_scale, np.float32), keep_dtype=True)], name="embeds_scale")
    if dtype == "fp16":
        x = b.node("Cast", [x], to=TensorProto.FLOAT16, name="embeds_cast")
    if proj is not None:  # small_to_mtp_projection (1.7B: talker hidden 2048 -> predictor hidden 1024)
        x = b.node("MatMul", [x, b.init("proj.weight", proj["weight"].T.numpy() * res_scale)], name="proj_matmul")
        x = b.node("Add", [x, b.init("proj.bias", proj["bias"].numpy() * res_scale)], name="proj_add")

    cos, sin = rope_cache(hd, cfg["rope_theta"], max_pos)
    cos_name = b.init("cos_cache", cos); sin_name = b.init("sin_cache", sin)
    shape_q = b.const_i64([0, 0, nh, hd], "shape_q_heads"); shape_k = b.const_i64([0, 0, nkv, hd], "shape_k_heads")
    shape_qf = b.const_i64([0, 0, nh * hd], "shape_q_flat"); shape_kf = b.const_i64([0, 0, nkv * hd], "shape_k_flat")
    split_qkv = b.const_i64([nh * hd, nkv * hd, nkv * hd], "split_qkv")
    inter = cfg["intermediate_size"]
    split_mlp = b.const_i64([inter, inter], "split_mlp")

    def rms(x, wname, warr, nm, e=eps):
        if norm == "std":  # ONNX standard RMSNormalization (opset 23+)
            return b.node("RMSNormalization", [x, b.init(wname, warr)], name=nm, axis=-1, epsilon=e, stash_type=1)
        return b.node("SimplifiedLayerNormalization", [x, b.init(wname, warr)], name=nm, axis=-1, epsilon=e, stash_type=1)

    residual = None
    mlp_out = None
    for i in range(n_layers):
        p = f"layers.{i}."
        if i == 0:
            h = rms(x, f"{p}input_layernorm.weight", w[p + "input_layernorm.weight"].numpy(), f"L{i}/in_norm", res_eps)
            residual = x
        else:
            ln_in = b.init(f"{p}input_layernorm.weight", w[p + "input_layernorm.weight"].numpy())
            h, _, _, residual = b.node("SkipSimplifiedLayerNormalization", [mlp_out, residual, ln_in], n_out=4, domain=MS,
                                       name=f"L{i}/in_norm", epsilon=res_eps)
        qkv_w = torch.cat([w[p + "self_attn.q_proj.weight"], w[p + "self_attn.k_proj.weight"], w[p + "self_attn.v_proj.weight"]], 0)
        qkv = b.node("MatMul", [h, b.init(f"{p}qkv_proj.weight", qkv_w.T.numpy())], name=f"L{i}/qkv_proj/MatMul")
        q, k, v = b.node("Split", [qkv, split_qkv], n_out=3, name=f"L{i}/qkv_split", axis=-1)
        gqa_extra, gqa_attrs = [], {}
        if qk_norm == "gqa":
            # ORT 1.32: per-head q/k RMSNorm inside GroupQueryAttention (inputs 14/15, CUDA and WebGPU EPs only)
            gqa_extra = ["", "", "", "", "",
                         b.init(f"{p}q_norm.weight", w[p + "self_attn.q_norm.weight"].numpy()),
                         b.init(f"{p}k_norm.weight", w[p + "self_attn.k_norm.weight"].numpy())]
            gqa_attrs = dict(qk_norm_epsilon=float(eps))
        else:
            q = b.node("Reshape", [q, shape_q], name=f"L{i}/q_heads")
            q = rms(q, f"{p}q_norm.weight", w[p + "self_attn.q_norm.weight"].numpy(), f"L{i}/q_norm")
            q = b.node("Reshape", [q, shape_qf], name=f"L{i}/q_flat")
            k = b.node("Reshape", [k, shape_k], name=f"L{i}/k_heads")
            k = rms(k, f"{p}k_norm.weight", w[p + "self_attn.k_norm.weight"].numpy(), f"L{i}/k_norm")
            k = b.node("Reshape", [k, shape_kf], name=f"L{i}/k_flat")
        attn, _, _ = b.node("GroupQueryAttention",
                            [q, k, v, f"past_key_values.{i}.key", f"past_key_values.{i}.value", "seqlens_k",
                             "total_sequence_length", cos_name, sin_name] + gqa_extra,
                            n_out=3, domain=MS, name=f"L{i}/attn",
                            outs=[f"L{i}/attn/out", f"present.{i}.key", f"present.{i}.value"],
                            num_heads=nh, kv_num_heads=nkv, do_rotary=1, rotary_interleaved=0,
                            scale=float(hd ** -0.5), **gqa_attrs)
        o = b.node("MatMul", [attn, b.init(f"{p}o_proj.weight", w[p + "self_attn.o_proj.weight"].T.numpy() * res_scale)], name=f"L{i}/o_proj/MatMul")
        ln_post = b.init(f"{p}post_attention_layernorm.weight", w[p + "post_attention_layernorm.weight"].numpy())
        h2, _, _, residual = b.node("SkipSimplifiedLayerNormalization", [o, residual, ln_post], n_out=4, domain=MS,
                                    name=f"L{i}/post_norm", epsilon=res_eps)
        gu_w = torch.cat([w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"] * mlp_scale], 0)
        gu = b.node("MatMul", [h2, b.init(f"{p}gate_up_proj.weight", gu_w.T.numpy())], name=f"L{i}/gate_up_proj/MatMul")
        g, u = b.node("Split", [gu, split_mlp], n_out=2, name=f"L{i}/mlp_split", axis=-1)
        act = b.node("Mul", [g, b.node("Sigmoid", [g], name=f"L{i}/silu_sig")], name=f"L{i}/silu")
        mlp_out = b.node("MatMul", [b.node("Mul", [act, u], name=f"L{i}/gate_mul"),
                                    b.init(f"{p}down_proj.weight", w[p + "mlp.down_proj.weight"].T.numpy() * (res_scale / mlp_scale))],
                         name=f"L{i}/down_proj/MatMul")
        b.outputs.append(helper.make_tensor_value_info(f"present.{i}.key", T, [1, nkv, "total_seq", hd]))
        b.outputs.append(helper.make_tensor_value_info(f"present.{i}.value", T, [1, nkv, "total_seq", hd]))

    fn = b.init("norm.weight", w["norm.weight"].numpy())
    hn, _, _, _ = b.node("SkipSimplifiedLayerNormalization", [mlp_out, residual, fn], n_out=4, domain=MS, name="final_norm", epsilon=res_eps)
    # last token: Slice[-1:] + Reshape (a scalar Gather(-1) gets rewritten by ORT's GatherToSlice into an empty slice)
    last = b.node("Slice", [hn, b.const_i64([-1], "last_start"), b.const_i64([2**62], "last_end"), b.const_i64([1], "last_axis")], name="last_token")
    last = b.node("Reshape", [last, b.const_i64([1, H], "shape_last")], name="last_token_flat")  # [1,H]

    if head_kind == "single":
        logits = b.node("MatMul", [last, b.init("lm_head.weight", w["lm_head.weight"].T.numpy())], name="lm_head/MatMul")
        hid = last
        if dtype == "fp16":
            hid = b.node("Cast", [last], to=TensorProto.FLOAT, name="hidden_cast", outs=["hidden"])
        else:
            hid = b.node("Identity", [last], name="hidden_id", outs=["hidden"])
        b.outputs.insert(0, helper.make_tensor_value_info("hidden", TensorProto.FLOAT, [1, H]))
    else:
        if head_mode == "gather":
            heads = np.stack([w[f"lm_head.{j}.weight"].T.numpy() for j in range(cfg["num_code_groups"] - 1)], 0)  # [15,H,V]
            hw = b.node("Gather", [b.init("lm_heads.weight", heads), "head_index"], name="lm_head/select", axis=0)
        else:
            hw = "lm_head_weight"
        logits = b.node("MatMul", [last, hw], name="lm_head/MatMul")
    if dtype == "fp16":
        b.node("Cast", [logits], to=TensorProto.FLOAT, name="logits_cast", outs=["logits"])
    else:
        b.node("Identity", [logits], name="logits_id", outs=["logits"])
    V = cfg["vocab_size"]
    b.outputs.insert(0, helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, V]))
    return b.model(opset)


def save(model, path, check=True):
    data = os.path.basename(path) + ".data"
    if os.path.exists(path + ".data"):
        os.remove(path + ".data")
    onnx.save_model(model, path, save_as_external_data=True, all_tensors_to_one_file=True, location=data, size_threshold=1024)
    if check:
        onnx.checker.check_model(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF Qwen3-TTS folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", choices=["fp32", "fp16"], default="fp32")
    ap.add_argument("--opset", type=int, default=24)
    ap.add_argument("--max-pos", type=int, default=8192, help="RoPE cache length of the talker (tokens)")
    ap.add_argument("--skip-embeddings", action="store_true")
    ap.add_argument("--head-mode", choices=["gather", "input"], default="gather",
                    help="code predictor heads: gather = 15 heads inside the graph (GPU); input = selected head bound by the app (CPU, zero-copy)")
    ap.add_argument("--norm", choices=["std", "ms"], default="std", help="std: ONNX RMSNormalization-23; ms: ORT SimplifiedLayerNormalization")
    ap.add_argument("--smooth", help="act_stats.npz from calibrate.py: fold SmoothQuant scales into the weights")
    ap.add_argument("--alpha", type=float, default=0.5, help="SmoothQuant migration strength")
    ap.add_argument("--fp16-res-scale", type=float, default=0.25, help="fp16 only: residual-stream scale folded into weights")
    ap.add_argument("--qk-norm", choices=["node", "gqa"], default="node",
                    help="gqa: q/k RMSNorm fused into GroupQueryAttention (ORT 1.32, CUDA/WebGPU only; the CPU EP rejects it)")
    ap.add_argument("--fp16-mlp-scale", type=float, default=0.125, help="fp16 only: gate*up product scale folded into weights")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rs, ms = (a.fp16_res_scale, a.fp16_mlp_scale) if a.dtype == "fp16" else (1.0, 1.0)
    cfg = json.load(open(os.path.join(a.model, "config.json"), encoding="utf-8"))
    tc = cfg["talker_config"]; cc = tc["code_predictor_config"]
    st = os.path.join(a.model, "model.safetensors")

    # --- talker ---
    tw = load_weights(st, "talker.model.")
    tw["lm_head.weight"] = load_weights(st, "talker.codec_head.")["weight"]
    stats = dict(np.load(a.smooth)) if a.smooth else None
    if stats:
        apply_smoothing(tw, stats, "talker", tc["num_hidden_layers"], tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"], a.alpha)
    m = build_decoder("qwen3_tts_talker", tw, tc, tc["num_hidden_layers"], a.dtype, a.opset, "single", a.max_pos, norm=a.norm,
                      res_scale=rs, mlp_scale=ms, qk_norm=a.qk_norm)
    save(m, os.path.join(a.out, "talker.onnx"), a.norm == "std")
    print("talker.onnx written", flush=True)

    # --- code predictor ---
    cw = load_weights(st, "talker.code_predictor.model.")
    for k, v in load_weights(st, "talker.code_predictor.lm_head.").items():
        cw["lm_head." + k] = v
    proj = None
    pw = load_weights(st, "talker.code_predictor.small_to_mtp_projection.")
    if pw:
        proj = pw
    cc = dict(cc); cc["num_code_groups"] = tc["num_code_groups"]
    if stats:
        apply_smoothing(cw, stats, "cp", cc["num_hidden_layers"], cc["num_attention_heads"], cc["num_key_value_heads"], cc["head_dim"], a.alpha)
    m = build_decoder("qwen3_tts_code_predictor", cw, cc, cc["num_hidden_layers"], a.dtype, a.opset, "multi",
                      cc["num_code_groups"] + 2, proj, norm=a.norm, head_mode=a.head_mode,
                      res_scale=rs, mlp_scale=ms, qk_norm=a.qk_norm)
    save(m, os.path.join(a.out, "code_predictor.onnx"), a.norm == "std")
    print("code_predictor.onnx written", flush=True)

    heads = np.stack([cw[f"lm_head.{j}.weight"].T.numpy() for j in range(tc["num_code_groups"] - 1)], 0)  # [15,H,V]
    heads.astype(np.float16 if a.dtype == "fp16" else np.float32).tofile(
        os.path.join(a.out, f"cp_lm_heads.{'f16' if a.dtype == 'fp16' else 'f32'}.bin"))
    if a.skip_embeddings:
        return
    # --- embedding tables (fp16 raw, row-major) ---
    with torch.no_grad():
        txt = load_weights(st, "talker.model.text_embedding.")["weight"]  # [Vt, 2048]
        tp = load_weights(st, "talker.text_projection.")
        fc1w, fc1b, fc2w, fc2b = tp["linear_fc1.weight"], tp["linear_fc1.bias"], tp["linear_fc2.weight"], tp["linear_fc2.bias"]
        act = torch.nn.SiLU() if tc["hidden_act"] == "silu" else torch.nn.GELU()
        outp = np.lib.format.open_memmap(os.path.join(a.out, "tmp_text.npy"), mode="w+", dtype=np.float16,
                                         shape=(txt.shape[0], tc["hidden_size"]))
        for s in range(0, txt.shape[0], 8192):
            e = txt[s:s + 8192]
            outp[s:s + e.shape[0]] = (act(e @ fc1w.T + fc1b) @ fc2w.T + fc2b).numpy().astype(np.float16)
        outp.flush()
        np.asarray(outp).tofile(os.path.join(a.out, "text_embed_proj.f16.bin"))
        del outp
        os.remove(os.path.join(a.out, "tmp_text.npy"))
        tw["codec_embedding.weight"].numpy().astype(np.float16).tofile(os.path.join(a.out, "codec_embed.f16.bin"))
        cpe = np.stack([cw[f"codec_embedding.{j}.weight"].numpy() for j in range(tc["num_code_groups"] - 1)], 0)
        cpe.astype(np.float16).tofile(os.path.join(a.out, "cp_codec_embed.f16.bin"))
    print("embeddings written", flush=True)

    # --- runtime config for the C# app ---
    rc = {
        "model": os.path.basename(os.path.normpath(a.model)),
        "precision": a.dtype,
        "head_mode": a.head_mode,
        "hidden_size": tc["hidden_size"],
        "talker": {"layers": tc["num_hidden_layers"], "kv_heads": tc["num_key_value_heads"], "head_dim": tc["head_dim"],
                   "vocab_size": tc["vocab_size"], "max_positions": a.max_pos},
        "code_predictor": {"layers": cc["num_hidden_layers"], "kv_heads": cc["num_key_value_heads"], "head_dim": cc["head_dim"],
                           "vocab_size": cc["vocab_size"], "max_positions": cc["num_code_groups"] + 2},
        "num_code_groups": tc["num_code_groups"],
        "text_vocab_size": tc["text_vocab_size"],
        "tokens": {k: cfg[k] for k in ["im_start_token_id", "im_end_token_id", "assistant_token_id",
                                       "tts_bos_token_id", "tts_eos_token_id", "tts_pad_token_id"]},
        "codec": {k: tc[k] for k in ["codec_bos_id", "codec_eos_token_id", "codec_think_id", "codec_nothink_id",
                                     "codec_pad_id", "codec_think_bos_id", "codec_think_eos_id"]},
        "languages": tc["codec_language_id"],
        "speakers": tc["spk_id"],
        "speaker_dialect": tc["spk_is_dialect"],
        "sample_rate": 24000, "samples_per_frame": 1920,
    }
    json.dump(rc, open(os.path.join(a.out, "qwen3_tts_onnx.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    for f in ["vocab.json", "merges.txt", "tokenizer_config.json", "generation_config.json"]:
        shutil.copy(os.path.join(a.model, f), os.path.join(a.out, f))
    print("done", flush=True)


if __name__ == "__main__":
    main()
