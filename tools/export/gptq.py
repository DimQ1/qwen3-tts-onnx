"""GPTQ for the native engine's weight-only block quantization (no training, closed-form per layer).

For a projection y = x . W (W [K, N], one fp16 scale per `block` input rows of each output column) round-to-nearest
minimises |W - Q| per weight; GPTQ minimises the layer's output error |X (W - Q)|^2 = tr((W-Q)^T H (W-Q)) with
H = X^T X from calibration activations. It rounds input rows one at a time and moves each row's rounding error onto
the rows not rounded yet, along the inverse Hessian (Optimal Brain Surgeon update). Rows with no activation energy
can absorb error for free; correlated inputs compensate each other.

The output is a model folder with the weights replaced by their dequantized GPTQ values ("fake quant"). Group scales
are exactly representable (fp16, max level hit), so export_native.py on this folder reproduces the same integer
levels, and quant_eval.py measures it directly.

  # 1) Hessians of every projection input (teacher-forced fp32 run on calibration references)
  python gptq.py collect --model models/qwen3-tts-0.6b-cv/fp32 --ref results/calib/cal_*.json --out models/exp/hess_cp.npz --graph code_predictor
  # 2) quantize
  python gptq.py quant --src models/qwen3-tts-0.6b-cv/fp32 --hess models/exp/hess_cp.npz --dst models/exp/cp_gptq6 --graph code_predictor --bits 6 --block 32
"""
import argparse, glob, json, os, shutil, sys, time
import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ort_generate import Lm  # noqa: E402
from quant_eval import tables, run  # noqa: E402

MIN_SCALE = 6.2e-5
# projection -> graph tensor that feeds it
INPUTS = {"qkv_proj": "L{i}/in_norm/out0", "o_proj": "L{i}/attn/out", "gate_up_proj": "L{i}/post_norm/out0",
          "down_proj": "L{i}/gate_mul/out0"}


# ---------------------------------------------------------------- collect

class HessRecorder(Lm):
    def __init__(self, path, layers, kvh, hd, so):
        m = onnx.load(path, load_external_data=False)
        have = {o for n in m.graph.node for o in n.output}
        self.names = {}
        for i in range(layers):
            for p, pat in INPUTS.items():
                t = pat.format(i=i)
                assert t in have, t
                m.graph.output.append(onnx.helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None))
                self.names[f"layers.{i}.{p}"] = t
        self.cpath = path.replace(".onnx", ".hess.onnx")
        onnx.save_model(m, self.cpath)
        super().__init__(self.cpath, layers, kvh, hd, so)
        self.H, self.n, self.mean = {}, {}, {}

    def run(self, embeds, head_index=None):
        res = super().run(embeds, head_index)
        for key, t in self.names.items():
            x = res[t].reshape(-1, res[t].shape[-1]).astype(np.float32)
            if key not in self.H:
                self.H[key] = np.zeros((x.shape[1], x.shape[1])); self.n[key] = 0; self.mean[key] = np.zeros(x.shape[1])
                self.buf = getattr(self, "buf", {}); self.buf[key] = []
            self.buf[key].append(x.copy())
            self.n[key] += x.shape[0]
            if sum(len(b) for b in self.buf[key]) >= 1024:
                self.flush(key)
        return res

    def flush(self, key=None):
        """Rows are batched: one [K, K] GEMM per 1024 rows instead of a rank-1 update per call."""
        for k in ([key] if key else list(getattr(self, "buf", {}))):
            if self.buf[k]:
                X = np.concatenate(self.buf[k]).astype(np.float64)
                self.H[k] += X.T @ X
                self.mean[k] += X.sum(0)
                self.buf[k] = []


def collect(a):
    cfg = json.load(open(os.path.join(a.model, "qwen3_tts_onnx.json"), encoding="utf-8"))
    so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.intra_op_num_threads = os.cpu_count() // 2
    tc, cc = cfg["talker"], cfg["code_predictor"]
    rec_t = a.graph == "talker"
    t = (HessRecorder if rec_t else Lm)(os.path.join(a.model, "talker.onnx"), tc["layers"], tc["kv_heads"], tc["head_dim"], so)
    c = (Lm if rec_t else HessRecorder)(os.path.join(a.model, "code_predictor.onnx"), cc["layers"], cc["kv_heads"], cc["head_dim"], so)
    rec = t if rec_t else c
    txt, cod, cpe = tables(a.model, cfg)
    refs = sorted({p for r in a.ref for p in glob.glob(r)})
    for refp in refs:
        ref = json.load(open(refp, encoding="utf-8"))
        t0 = time.time()
        run(cfg, t, c, ref, txt, cod, cpe, cfg["num_code_groups"], 0)
        print(f"{os.path.basename(refp)}: {len(ref['codes'])} frames, {time.time() - t0:.0f} s", flush=True)
    rec.flush()
    out = {}
    for k in rec.H:
        out[k + ".H"] = (rec.H[k] / rec.n[k]).astype(np.float32)
        out[k + ".mean"] = (rec.mean[k] / rec.n[k]).astype(np.float32)
    out["tokens"] = np.array(next(iter(rec.n.values())))
    np.savez(a.out, **out)
    os.remove(rec.cpath)
    print(f"{a.out}: {len(rec.H)} matrices, {out['tokens']} tokens each")


# ---------------------------------------------------------------- quantize

def scales(wg, qmax):
    """fp16 group scales (as float32) for wg [rows, N]: max level is hit exactly, as export_native.quant_blocks."""
    return np.maximum(np.abs(wg).max(0) / qmax, MIN_SCALE).astype(np.float16).astype(np.float32)


def rtn(w, bits, block):
    qmax = 2 ** (bits - 1) - 1
    K, N = w.shape
    out = np.empty_like(w)
    for g in range(0, K, block):
        s = scales(w[g:g + block], qmax)
        out[g:g + block] = np.clip(np.round(w[g:g + block] / s), -qmax, qmax) * s
    return out


def gptq(w, H, bits, block, damp=0.01, blk=128, act_order=False):
    """W [K, N] (input rows), H [K, K]; returns the dequantized GPTQ weights (same block-scale format as rtn).
    act_order: rows are rounded in order of decreasing H diagonal (activation energy), so the error of the
    important rows can still be absorbed by many others; group scales are then fixed up front from the original
    rows ("static groups"), which keeps the storage format (contiguous groups of `block` rows) unchanged."""
    qmax = 2 ** (bits - 1) - 1
    W = w.astype(np.float64).copy()
    K, N = W.shape
    H = H.astype(np.float64).copy()
    dead = np.diag(H) == 0
    H[dead, dead] = 1
    W[dead] = 0
    if act_order:
        S0 = np.stack([scales(W[g:g + block], qmax) for g in range(0, K, block)]).astype(np.float64)
        perm = np.argsort(-np.diag(H), kind="stable")
        W, H = W[perm], H[np.ix_(perm, perm)]
        H[np.diag_indices(K)] += damp * np.mean(np.diag(H))
        L = np.linalg.cholesky(H)
        Hinv = np.linalg.cholesky(np.linalg.inv(L).T @ np.linalg.inv(L)).T
        Q = np.zeros_like(W)
        for i1 in range(0, K, blk):
            i2 = min(i1 + blk, K)
            W1 = W[i1:i2].copy(); E1 = np.zeros_like(W1); Hi = Hinv[i1:i2, i1:i2]
            for i in range(i2 - i1):
                s = S0[perm[i1 + i] // block]
                wr = W1[i]
                q = np.clip(np.round(wr / s), -qmax, qmax) * s
                Q[i1 + i] = q
                e = (wr - q) / Hi[i, i]
                W1[i:] -= np.outer(Hi[i, i:], e)
                E1[i] = e
            W[i2:] -= Hinv[i1:i2, i2:].T @ E1
        out = np.empty_like(Q); out[perm] = Q
        return out.astype(np.float32), S0.astype(np.float16)
    H[np.diag_indices(K)] += damp * np.mean(np.diag(H))
    L = np.linalg.cholesky(H)
    Hinv = np.linalg.cholesky(np.linalg.inv(L).T @ np.linalg.inv(L)).T          # upper factor of H^-1
    Q = np.zeros_like(W)
    S = np.zeros((K // block, N))
    assert blk % block == 0
    for i1 in range(0, K, blk):
        i2 = min(i1 + blk, K)
        W1 = W[i1:i2].copy()
        E1 = np.zeros_like(W1)
        Hi = Hinv[i1:i2, i1:i2]
        s = None
        for i in range(i2 - i1):
            if i % block == 0:
                s = scales(W1[i:i + block], qmax).astype(np.float64)
                S[(i1 + i) // block] = s
            wr = W1[i]
            q = np.clip(np.round(wr / s), -qmax, qmax) * s
            Q[i1 + i] = q
            e = (wr - q) / Hi[i, i]
            W1[i:] -= np.outer(Hi[i, i:], e)
            E1[i] = e
        W[i2:] -= Hinv[i1:i2, i2:].T @ E1
    return Q.astype(np.float32), S.astype(np.float16)


def levels(q, s, block):
    """Integer levels of dequantized q [K, N] with group scales s [K/block, N]."""
    K, N = q.shape
    return np.round(q.reshape(K // block, block, N) / s.astype(np.float32)[:, None, :]).astype(np.int8).reshape(K, N)


def out_err(w, q, H):
    d = (w - q).astype(np.float64)
    return float(np.sum(d * (H.astype(np.float64) @ d)))      # tr(D^T H D) through BLAS (3-operand einsum is a naive K*K*N loop)


def lowrank_fix(w, q, H, mean, rank, damp=0.01):
    """Best rank-r correction UV^T of the error E = W - Q in the activation metric: min |L^T (E - UV^T)|_F with
    H = L L^T is the SVD of L^T E, mapped back by L^-T. Returns (Q + UV^T, share of output error removed per
    rank in `ranks`, share of the error that is a pure mean shift (bias-correctable))."""
    E = (w - q).astype(np.float64)
    Hd = H.astype(np.float64).copy()
    Hd[np.diag_indices(len(Hd))] += damp * np.mean(np.diag(Hd)) * 1e-2
    L = np.linalg.cholesky(Hd)
    M = L.T @ E
    U, sv, Vt = np.linalg.svd(M, full_matrices=False)
    tot = float((sv ** 2).sum())
    shares = {r: float((sv[:r] ** 2).sum()) / tot for r in (4, 8, 16, 32, 64)}
    mu = mean.astype(np.float64) @ E
    mean_share = float(mu @ mu) / tot
    fix = q
    if rank:
        A = np.linalg.solve(L.T, U[:, :rank] * sv[:rank])          # L^-T U S  [K, r]
        A = A.astype(np.float16).astype(np.float64); B = Vt[:rank].astype(np.float16).astype(np.float64)
        fix = (q + A @ B).astype(np.float32)
    return fix, shares, mean_share


def fake_act_quant(m, bits, block=32, skip=()):
    """Insert per-`block` symmetric activation rounding (scale max|x| / (2^(bits-1)-1)) before every projection MatMul,
    as the native kernel's dynamic int8 activations would compute."""
    h = onnx.helper
    qmax = float(2 ** (bits - 1) - 1)
    inits = {i.name for i in m.graph.initializer}
    new_nodes, n_ins = [], 0
    m.graph.initializer.extend([numpy_helper.from_array(np.array([0, -1, block], np.int64), "aq/shape"),
                                numpy_helper.from_array(np.array(qmax, np.float32), "aq/qmax"),
                                numpy_helper.from_array(np.array(1e-30, np.float32), "aq/eps"),
                                numpy_helper.from_array(np.array([-1], np.int64), "aq/axes")])
    for nd in m.graph.node:
        w = nd.input[1] if nd.op_type == "MatMul" and len(nd.input) > 1 else ""
        if w in inits and w.split(".")[-2] in INPUTS and w not in skip:   # skip: 8-bit matrices (int16-activation kernel)
            x, p = nd.input[0], f"aq{n_ins}/"
            new_nodes += [
                h.make_node("Shape", [x], [p + "shp"]),
                h.make_node("Reshape", [x, "aq/shape"], [p + "xb"]),
                h.make_node("Abs", [p + "xb"], [p + "ab"]),
                h.make_node("ReduceMax", [p + "ab", "aq/axes"], [p + "mx"], keepdims=1),
                h.make_node("Div", [p + "mx", "aq/qmax"], [p + "s0"]),
                h.make_node("Max", [p + "s0", "aq/eps"], [p + "s"]),
                h.make_node("Div", [p + "xb", p + "s"], [p + "xs"]),
                h.make_node("Round", [p + "xs"], [p + "xr"]),
                h.make_node("Mul", [p + "xr", p + "s"], [p + "xq"]),
                h.make_node("Reshape", [p + "xq", p + "shp"], [p + "out"]),
            ]
            nd.input[0] = p + "out"
            n_ins += 1
        new_nodes.append(nd)
    del m.graph.node[:]
    m.graph.node.extend(new_nodes)
    print(f"  activation rounding ({bits}-bit, block {block}) before {n_ins} MatMuls")


def smooth(m, hess, alpha, kv_heads, head_dim):
    """SmoothQuant, exact: divide every projection input by a per-channel s and fold s into the weights, so the
    dynamic int8 activations (one scale per 32-block) see equalized channels. s = a^alpha / w^(1 - alpha) with a the
    channel RMS (sqrt of the H diagonal) and w the largest weight of that input row; geometric mean of s = 1.
    The division lands where the input is produced: RMSNorm gamma (qkv, gate_up), the up_proj columns (down_proj:
    x = silu(gate) * up), the V columns (o_proj; both query heads of a KV head share one s). H and the means are
    rescaled analytically (H' = D^-1 H D^-1). Returns the new norm weights (exported with the levels)."""
    init = {t.name: i for i, t in enumerate(m.graph.initializer)}
    get = lambda n: numpy_helper.to_array(m.graph.initializer[init[n]]).astype(np.float64)
    put = lambda n, x: m.graph.initializer[init[n]].CopyFrom(numpy_helper.from_array(x.astype(np.float32), n))

    def factor(a, wmax):
        s = np.maximum(a, 1e-6) ** alpha / np.maximum(wmax, 1e-8) ** (1 - alpha)
        return s / np.exp(np.mean(np.log(s)))

    def rescale(key, s):
        hess[key + ".H"] = (hess[key + ".H"] / np.outer(s, s)).astype(np.float32)
        hess[key + ".mean"] = (hess[key + ".mean"] / s).astype(np.float32)

    rms = lambda key: np.sqrt(np.maximum(np.diag(hess[key + ".H"]).astype(np.float64), 0))
    extra, i = {}, 0
    while f"layers.{i}.qkv_proj.weight" in init:
        p = f"layers.{i}."
        wqkv, wgu, wd, wo = (get(p + n + ".weight") for n in ("qkv_proj", "gate_up_proj", "down_proj", "o_proj"))
        inter = wgu.shape[1] // 2
        nh = wo.shape[0] // head_dim
        grp = nh // kv_heads
        # qkv <- input_layernorm
        s = factor(rms(p + "qkv_proj"), np.abs(wqkv).max(1))
        extra[p + "input_layernorm.weight"] = get(p + "input_layernorm.weight") / s
        wqkv *= s[:, None]; rescale(p + "qkv_proj", s)
        # gate_up <- post_attention_layernorm
        s = factor(rms(p + "gate_up_proj"), np.abs(wgu).max(1))
        extra[p + "post_attention_layernorm.weight"] = get(p + "post_attention_layernorm.weight") / s
        wgu *= s[:, None]; rescale(p + "gate_up_proj", s)
        # down_proj <- up columns
        s = factor(rms(p + "down_proj"), np.abs(wd).max(1))
        wgu[:, inter:] /= s[None, :]; wd *= s[:, None]; rescale(p + "down_proj", s)
        # o_proj <- V columns (one s per KV channel, shared by the group's query heads)
        a = rms(p + "o_proj").reshape(kv_heads, grp, head_dim).max(1)
        w = np.abs(wo).max(1).reshape(kv_heads, grp, head_dim).max(1)
        sv = factor(a.reshape(-1), w.reshape(-1))
        voff = (nh + kv_heads) * head_dim
        wqkv[:, voff:voff + kv_heads * head_dim] /= sv[None, :]
        so = np.repeat(sv.reshape(kv_heads, 1, head_dim), grp, 1).reshape(-1)
        wo *= so[:, None]; rescale(p + "o_proj", so)
        for n, x in (("qkv_proj", wqkv), ("gate_up_proj", wgu), ("down_proj", wd), ("o_proj", wo)):
            put(p + n + ".weight", x)
        for n in ("input_layernorm", "post_attention_layernorm"):
            put(p + n + ".weight", extra[p + n + ".weight"])
        i += 1
    print(f"  smoothed {i} layers (alpha {alpha})")
    return {k: v.astype(np.float32) for k, v in extra.items()}


def quant(a):
    hess = np.load(a.hess) if a.hess else None
    os.makedirs(a.dst, exist_ok=True)
    for f in os.listdir(a.src):
        if not f.endswith((".onnx", ".onnx.data")) and not os.path.isdir(os.path.join(a.src, f)):
            shutil.copy2(os.path.join(a.src, f), a.dst)
    for name in ("talker", "code_predictor"):
        src = os.path.join(a.src, name + ".onnx")
        if name != a.graph:   # untouched graph: the 0.3 GB predictor is copied (for quant_eval), the 1.8 GB talker is not
            if name == "code_predictor":
                for f in (name + ".onnx", name + ".onnx.data"):
                    shutil.copy2(os.path.join(a.src, f), a.dst)
            continue
        m = onnx.load(src, load_external_data=True)
        if True:
            tot = {"rtn": 0.0, "new": 0.0}
            lev = {}
            if a.smooth:
                cfg = json.load(open(os.path.join(a.src, "qwen3_tts_onnx.json"), encoding="utf-8"))[name]
                hess = {k: hess[k] for k in hess.files} if hasattr(hess, "files") else hess
                lev.update(smooth(m, hess, a.smooth, cfg["kv_heads"], cfg["head_dim"]))
            for idx, t in enumerate(m.graph.initializer):
                key = t.name[:-len(".weight")] if t.name.endswith(".weight") else None
                if key is None or not key.split(".")[-1] in INPUTS or (a.proj and key.split(".")[-1] not in a.proj):
                    continue
                w = numpy_helper.to_array(t).astype(np.float32)
                bits = a.bits
                layer = int(key.split(".")[1])
                if a.bits_map:
                    for spec in a.bits_map.split(","):
                        k, v = spec.split("=")
                        if k in key:
                            bits = int(v)
                if a.method == "none":
                    continue
                q_rtn = rtn(w, bits, a.block)
                if a.method == "gptq":
                    Hm = hess[key + ".H"]
                    q, s = gptq(w, Hm, bits, a.block, a.damp, act_order=a.act_order)
                    lv = levels(q, s, a.block)
                    assert np.abs(lv).max() <= 2 ** (bits - 1) - 1
                    assert np.allclose(lv.reshape(-1, a.block, w.shape[1]) * s.astype(np.float32)[:, None, :], q.reshape(-1, a.block, w.shape[1]), rtol=0, atol=1e-7)
                    lev[t.name] = lv; lev[t.name + ".scale"] = s; lev[t.name + ".bits"] = np.array([bits, a.block])
                    e_r, e_g = out_err(w, q_rtn, Hm), out_err(w, q, Hm)
                    tot["rtn"] += e_r; tot["new"] += e_g
                    print(f"  {key:28s} {w.shape} b{bits}: output err rtn {e_r:.4g} -> gptq {e_g:.4g} ({e_g / e_r:.2f}x)", flush=True)
                else:
                    q = q_rtn
                if a.analyze or a.lowrank:
                    q2, shares, msh = lowrank_fix(w, q, hess[key + ".H"], hess[key + ".mean"], a.lowrank)
                    print(f"  {'':28s} mean-shift share {msh:.3f} | low-rank removes " +
                          " ".join(f"r{r}:{v:.2f}" for r, v in shares.items()), flush=True)
                    if a.lowrank:
                        e_l = out_err(w, q2, hess[key + ".H"]); tot["lr"] = tot.get("lr", 0.0) + e_l
                        print(f"  {'':28s} with rank {a.lowrank}: output err {e_l:.4g}", flush=True)
                        q = q2
                m.graph.initializer[idx].CopyFrom(numpy_helper.from_array(q, t.name))
                del layer
            if a.act_bits:
                fake_act_quant(m, a.act_bits, skip={k for k in lev if k + ".bits" in lev and lev[k + ".bits"][0] >= 8})
            if lev:
                np.savez(os.path.join(a.dst, name + ".levels.npz"), **lev)
            if a.method == "gptq":
                print(f"{name}: total output err rtn {tot['rtn']:.4g} -> gptq {tot['new']:.4g} ({tot['new'] / tot['rtn']:.2f}x)"
                      + (f" -> +rank {a.lowrank} {tot['lr']:.4g}" if "lr" in tot else ""))
        onnx.save(m, os.path.join(a.dst, name + ".onnx"), save_as_external_data=True, all_tensors_to_one_file=True,
                  location=name + ".onnx.data")
        print(f"{name}.onnx written", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--model", required=True)
    c.add_argument("--ref", required=True, nargs="+")
    c.add_argument("--out", required=True)
    c.add_argument("--graph", choices=["talker", "code_predictor"], default="code_predictor")
    q = sub.add_parser("quant")
    q.add_argument("--src", required=True)
    q.add_argument("--dst", required=True)
    q.add_argument("--hess")
    q.add_argument("--graph", choices=["talker", "code_predictor"], default="code_predictor")
    q.add_argument("--method", choices=["rtn", "gptq", "none"], default="gptq", help="none: keep --src weights (e.g. to add --act-bits to a quantized folder)")
    q.add_argument("--bits", type=int, default=6)
    q.add_argument("--bits-map", help="per-projection overrides, e.g. down_proj=8,o_proj=6")
    q.add_argument("--block", type=int, default=32)
    q.add_argument("--damp", type=float, default=0.01)
    q.add_argument("--proj", nargs="*")
    q.add_argument("--analyze", action="store_true", help="print the bias-correctable and low-rank-correctable error shares")
    q.add_argument("--lowrank", type=int, default=0, help="add the best rank-r fp16 correction U V^T of the quantization error")
    q.add_argument("--smooth", type=float, default=0, help="SmoothQuant alpha (0 = off): equalize projection inputs for int8 activations, exactly")
    q.add_argument("--act-order", action="store_true", help="GPTQ rows in order of decreasing activation energy (static group scales)")
    q.add_argument("--act-bits", type=int, default=0, help="also emulate dynamic activation rounding per 32-block (8: int8)")
    a = ap.parse_args()
    collect(a) if a.cmd == "collect" else quant(a)


if __name__ == "__main__":
    main()
