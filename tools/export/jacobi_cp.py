"""Can the code predictor's 15 sequential steps be replaced by a few parallel (Jacobi) passes?

Each frame the predictor samples codes 1..15 one by one; every step reads all predictor weights (66 MB at q6),
and the CPU is memory-bound. With the sampling noise of each position drawn up front, the sequential result is
the fixed point of the Jacobi iteration
    codes <- sample(predictor([h, c0, codes[1..14]]), noise)       (all 16 rows in one pass)
so iterating to convergence gives exactly the sequential codes, and every pass reads the weights once for all rows.
This script measures how many passes that takes (talker run teacher-forced on reference codes, fp32 ORT).

    python tools/export/jacobi_cp.py --model models/qwen3-tts-0.6b-cv/fp32 --ref results/calib/cal_en2.json results/calib/cal_ru2.json --frames 60
"""
import argparse, json, os, sys
import numpy as np
import onnx
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ort_generate import Lm  # noqa: E402
from quant_eval import tables, prompt  # noqa: E402

TOPK, TEMP = 50, 0.9


class CpRows(Lm):
    """Code predictor returning the final-norm output of every row (heads applied outside, one per row)."""

    def __init__(self, path, layers, kvh, hd, so):
        m = onnx.load(path, load_external_data=False)
        m.graph.output.append(onnx.helper.make_tensor_value_info("final_norm/out0", onnx.TensorProto.FLOAT, None))
        self.cpath = path.replace(".onnx", ".rows.onnx")
        onnx.save_model(m, self.cpath)
        super().__init__(self.cpath, layers, kvh, hd, so)

    def rows(self, embeds):
        self.reset()
        r = self.run(embeds, 0)
        return r["final_norm/out0"][0]


def topk_probs(logits):
    z = logits / TEMP
    idx = np.argpartition(-z, TOPK)[:TOPK]
    p = np.exp(z[idx] - z[idx].max())
    return idx, p / p.sum()


def sample(logits, noise, mode):
    """Exact sampler from the top-k tempered distribution, deterministic in (logits, noise)."""
    if mode == "gumbel":                       # noise: 2048 Gumbel values; argmax(z + g) over the top-k set
        z = logits / TEMP
        idx = np.argpartition(-z, TOPK)[:TOPK]
        return int(idx[np.argmax(z[idx] + noise[idx])])
    idx, p = topk_probs(logits)               # noise[0]: one uniform; inverse CDF over token ids in ascending order
    o = np.argsort(idx)
    c = np.cumsum(p[o])
    return int(idx[o][min(np.searchsorted(c, noise[0]), len(c) - 1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen3-tts-0.6b-cv/fp32")
    ap.add_argument("--ref", nargs="+", required=True)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.model, "qwen3_tts_onnx.json"), encoding="utf-8"))
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    tc, cc = cfg["talker"], cfg["code_predictor"]
    talker = Lm(os.path.join(a.model, "talker.onnx"), tc["layers"], tc["kv_heads"], tc["head_dim"], so)
    cp = CpRows(os.path.join(a.model, "code_predictor.onnx"), cc["layers"], cc["kv_heads"], cc["head_dim"], so)
    heads = np.fromfile(os.path.join(a.model, "cp_lm_heads.f32.bin"), np.float32).reshape(15, -1, 2048)
    txt, cod, cpe = tables(a.model, cfg)
    G = cfg["num_code_groups"]

    stats = {}
    for refp in a.ref:
        ref = json.load(open(refp, encoding="utf-8"))
        pre, pad = prompt(cfg, ref, txt, cod)
        talker.reset()
        r = talker.run(pre)
        prev = None
        for f, codes in enumerate(ref["codes"][: a.frames]):
            h, c0 = r["hidden"], codes[0]
            for seed in range(a.seeds):
                rng = np.random.default_rng(1000 * f + seed)
                for mode in ("gumbel", "cdf"):
                    noise = rng.gumbel(size=(16, 2048)) if mode == "gumbel" else rng.random((16, 1))

                    def emb(cs):  # rows: h, c0, cpe[0][c1], ..., cpe[13][c14]
                        return np.concatenate([h, cod[[c0]]] + [cpe[j - 1, cs[j]][None] for j in range(1, G - 1)], 0)[None]

                    # sequential reference (one row added at a time, same noise)
                    seq = [c0] + [0] * (G - 1)
                    for k in range(1, G):
                        hid = cp.rows(emb(seq)[:, : k + 1])
                        seq[k] = sample(hid[k] @ heads[k - 1], noise[k], mode)
                    for init in ("zero", "prev"):
                        g = [c0] + ([0] * (G - 1) if init == "zero" or prev is None else list(prev[1:]))
                        fixed, passes, rows = 1, 0, 0
                        while True:
                            hid = cp.rows(emb(g))
                            new = [c0] + [sample(hid[k] @ heads[k - 1], noise[k], mode) for k in range(1, G)]
                            passes += 1; rows += G - fixed
                            # positions up to the first one whose inputs changed are final
                            first_diff = next((k for k in range(1, G) if new[k] != g[k]), G)
                            g = new
                            if first_diff == G:
                                break
                            fixed = max(fixed + 1, first_diff + 1)
                        assert g == seq, (f, mode, init)
                        s = stats.setdefault((mode, init), [])
                        s.append((passes, rows))
            prev = codes
            e = cod[codes[0]] + sum(cpe[j - 1, codes[j]] for j in range(1, G)) + pad
            r = talker.run(e[None, None].astype(np.float32))
        print(f"{os.path.basename(refp)} done", flush=True)
    os.remove(cp.cpath)
    for (mode, init), s in stats.items():
        p = np.array([x[0] for x in s]); rw = np.array([x[1] for x in s])
        print(f"{mode:6s} init={init:4s}: passes mean {p.mean():.2f} (p50 {np.median(p):.0f}, p90 {np.percentile(p, 90):.0f}, max {p.max()})"
              f" | rows mean {rw.mean():.1f} | frames {len(p)}")


if __name__ == "__main__":
    main()
