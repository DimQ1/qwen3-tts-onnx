"""Speculative decoding for the code predictor: how well do cheap drafts of the predictor itself predict its codes?

The predictor samples codes 1..15 one by one, and each step reads all its weights (66 MB at q6) from memory.
Speculative decoding: a cheap draft proposes the remaining codes step by step, then the full predictor checks
all of them in ONE pass over the weights (rows = positions). With the sampling noise of every position drawn up
front (Gumbel-max over the top-k set, an exact sampler), the full model's sample at each position is compared
with the draft's; the first mismatch is replaced by the full model's sample, and drafting restarts after it.
The result equals sequential sampling with the same noise, so quality is unchanged by construction.

Drafts are made from the predictor's own weights without training: a subset of layers (layer skip) and/or
fewer weight bits (RTN). The script simulates the loop on teacher-forced talker states of reference phrases and
reports accepted codes per verify pass and a cost estimate in "full step" units.

    python tools/export/spec_cp.py --ref results/calib/cal_en2.json results/calib/cal_ru2.json --frames 40
"""
import argparse, json, os, sys
import numpy as np
import onnx
from onnx import numpy_helper

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ort_generate import Lm  # noqa: E402
from quant_eval import tables, prompt  # noqa: E402
import onnxruntime as ort  # noqa: E402

TOPK, TEMP, EPS = 50, 0.9, 1e-6
NH, KVH, HD = 16, 8, 128


def rms(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w


def rtn(w, bits, block=32):
    if bits >= 16:
        return w
    qmax = 2 ** (bits - 1) - 1
    K, N = w.shape
    g = w.reshape(K // block, block, N)
    s = np.maximum(np.abs(g).max(1, keepdims=True) / qmax, 6.2e-5)
    return (np.clip(np.round(g / s), -qmax, qmax) * s).reshape(K, N).astype(np.float32)


class NpPredictor:
    def __init__(self, W, layers, bits=16, head_bits=16):
        self.layers = list(layers)
        self.W = {}
        for i in self.layers:
            for p in ("qkv_proj", "o_proj", "gate_up_proj", "down_proj"):
                k = f"layers.{i}.{p}.weight"
                self.W[k] = rtn(W[k], bits)
        self.W.update({k: v for k, v in W.items() if "norm" in k})
        self.cos, self.sin = W["cos_cache"], W["sin_cache"]
        self.heads = np.stack([rtn(h, head_bits) for h in W["heads"]])

    def rope(self, x):  # x [S, H, D], non-interleaved (rotate half)
        S = x.shape[0]
        c, s = self.cos[:S, None, :], self.sin[:S, None, :]
        x1, x2 = x[..., : HD // 2], x[..., HD // 2:]
        return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], -1)

    def hidden(self, x):
        S = x.shape[0]
        mask = np.triu(np.full((S, S), -np.inf, np.float32), 1)
        for i in self.layers:
            L = lambda n: self.W[f"layers.{i}.{n}"]
            h = rms(x, L("input_layernorm.weight"))
            qkv = h @ L("qkv_proj.weight")
            q = rms(qkv[:, : NH * HD].reshape(S, NH, HD), L("q_norm.weight"))
            k = rms(qkv[:, NH * HD: (NH + KVH) * HD].reshape(S, KVH, HD), L("k_norm.weight"))
            v = qkv[:, (NH + KVH) * HD:].reshape(S, KVH, HD)
            q, k = self.rope(q), self.rope(k)
            k, v = np.repeat(k, NH // KVH, 1), np.repeat(v, NH // KVH, 1)
            a = np.einsum("shd,thd->hst", q, k) / np.sqrt(HD) + mask
            a = np.exp(a - a.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
            o = np.einsum("hst,thd->shd", a, v).reshape(S, NH * HD)
            x = x + o @ L("o_proj.weight")
            h = rms(x, L("post_attention_layernorm.weight"))
            gu = h @ L("gate_up_proj.weight")
            g, u = np.split(gu, 2, -1)
            x = x + (g / (1 + np.exp(-g)) * u) @ L("down_proj.weight")
        return rms(x, self.W["norm.weight"])

    def logits(self, x, rows):
        hid = self.hidden(x)
        return [hid[r] @ self.heads[r - 1] for r in rows]


def sample(logits, g):
    z = logits / TEMP
    idx = np.argpartition(-z, TOPK)[:TOPK]
    return int(idx[np.argmax(z[idx] + g[idx])])


def load_weights(model):
    m = onnx.load(os.path.join(model, "code_predictor.onnx"))
    W = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    W["heads"] = np.fromfile(os.path.join(model, "cp_lm_heads.f32.bin"), np.float32).reshape(15, -1, 2048)
    return W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen3-tts-0.6b-cv/fp32")
    ap.add_argument("--ref", nargs="+", required=True)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--drafts", default="0,4;0,1,4;0,2,4;0,1,2,4;0,1,3,4;all@4;all@3;0,1,4@4")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.model, "qwen3_tts_onnx.json"), encoding="utf-8"))
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    tc = cfg["talker"]
    talker = Lm(os.path.join(a.model, "talker.onnx"), tc["layers"], tc["kv_heads"], tc["head_dim"], so)
    txt, cod, cpe = tables(a.model, cfg)
    G = cfg["num_code_groups"]
    W = load_weights(a.model)
    full = NpPredictor(W, range(5))
    drafts = {}
    for d in a.drafts.split(";"):
        lay, _, bits = d.partition("@")
        layers = range(5) if lay == "all" else [int(x) for x in lay.split(",")]
        b = int(bits) if bits else 16
        drafts[d] = (NpPredictor(W, layers, b, max(b, 8)), len(list(layers)) / 5 * min(b, 6) / 6)

    # parity of the numpy predictor with ORT (first frame of the first reference)
    checked = False
    res = {d: [] for d in drafts}
    alpha = {d: np.zeros(15) for d in drafts}; nalpha = 0
    for refp in a.ref:
        ref = json.load(open(refp, encoding="utf-8"))
        pre, pad = prompt(cfg, ref, txt, cod)
        talker.reset()
        r = talker.run(pre)
        for f, codes in enumerate(ref["codes"][: a.frames]):
            h, c0 = r["hidden"], codes[0]

            def emb(cs, n):  # first n rows: h, c0, cpe[0][c1], ...
                rows = [h[0], cod[c0]] + [cpe[j - 1, cs[j]] for j in range(1, n - 1)]
                return np.stack(rows).astype(np.float32)

            if not checked:
                so2 = ort.SessionOptions()
                cp = Lm(os.path.join(a.model, "code_predictor.onnx"), 5, KVH, HD, so2)
                ref_logits = cp.run(emb([c0], 2)[None], 0)["logits"][0]
                mine = full.logits(emb([c0], 2), [1])[0]
                print(f"numpy vs ORT predictor: max |dlogit| {np.abs(ref_logits - mine).max():.2e}")
                checked = True
            for seed in range(a.seeds):
                gum = np.random.default_rng(1000 * f + seed).gumbel(size=(16, 2048)).astype(np.float32)
                # full model, sequential: all 15 positions in one pass give the same samples only if inputs are
                # the target's own codes, so compute them step by step (teacher-forced on its own samples)
                seq = [c0] + [0] * 15
                for k in range(1, G):
                    seq[k] = sample(full.logits(emb(seq, k + 1), [k])[0], gum[k])
                for d, (dm, cost) in drafts.items():
                    # per-position acceptance on the correct prefix
                    dl = dm.logits(emb(seq, G), range(1, G))
                    alpha[d] += np.array([sample(dl[k - 1], gum[k]) == seq[k] for k in range(1, G)])
                    # simulate the loop: draft from position p to 15, verify all in one pass
                    p, passes, dsteps, vrows = 1, 0, 0, 0
                    cur = list(seq[:1]) + [0] * 15
                    while p < G:
                        for k in range(p, G):           # draft steps (sequential, cheap)
                            cur[k] = sample(dm.logits(emb(cur, k + 1), [k])[0], gum[k]); dsteps += 1
                        vl = full.logits(emb(cur, G), range(p, G))  # one verify pass over rows p..15
                        passes += 1; vrows += G - p
                        for k in range(p, G):
                            t = sample(vl[k - p], gum[k])
                            if t != cur[k]:
                                cur[k] = t; p = k + 1
                                break
                        else:
                            p = G
                    assert cur == seq
                    res[d].append((passes, dsteps, vrows))
            nalpha += a.seeds
            e = cod[codes[0]] + sum(cpe[j - 1, codes[j]] for j in range(1, G)) + pad
            r = talker.run(e[None, None].astype(np.float32))
        print(f"{os.path.basename(refp)} done", flush=True)
    print("cost units: 1 = one full sequential step (15 per frame now); verify pass = 1 + 0.08/row (compute); draft step = its byte share")
    for d, s in res.items():
        s = np.array(s); dm, c = drafts[d]
        passes, dsteps, vrows = s.mean(0)
        cost = passes * 1.0 + vrows * 0.08 + dsteps * c
        al = alpha[d] / nalpha
        print(f"draft {d:10s} bytes {c:.2f} | accept {al.mean():.3f} (cb1 {al[0]:.2f}, cb15 {al[-1]:.2f}) | passes {passes:.2f}"
              f" draft steps {dsteps:.1f} rows {vrows:.1f} | cost {cost:.1f} vs 15 -> x{15 / cost:.2f}")


if __name__ == "__main__":
    main()
