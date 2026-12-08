"""Quantization quality vs the fp32 ONNX model (Python ORT, CPU).

Both models are teacher-forced with the same codes (the PyTorch greedy reference), so every step sees identical
inputs. Per step it compares the talker logits (codebook 0) and the code-predictor logits (codebooks 1..15):
  * KL(fp32 || candidate) of the softmax at temperature 0.9 (the sampling temperature),
  * top-1 agreement with the fp32 argmax.
This isolates the error each graph adds, without the divergence that free-running generation amplifies.

  python quant_eval.py --ref-model models/qwen3-tts-0.6b-cv/fp32 --model models/qwen3-tts-0.6b-cv/int8 \
      --ref results/reference/ref_en_full.json results/reference/ref_ru_full.json
"""
import argparse, json, os, sys
import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ort_generate import Lm  # noqa: E402


def load(model_dir, threads):
    cfg = json.load(open(os.path.join(model_dir, "qwen3_tts_onnx.json"), encoding="utf-8"))
    so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = threads
    tc, cc = cfg["talker"], cfg["code_predictor"]
    t = Lm(os.path.join(model_dir, "talker.onnx"), tc["layers"], tc["kv_heads"], tc["head_dim"], so)
    c = Lm(os.path.join(model_dir, "code_predictor.onnx"), cc["layers"], cc["kv_heads"], cc["head_dim"], so)
    return cfg, t, c


def tables(model_dir, cfg):
    H = cfg["hidden_size"]; G = cfg["num_code_groups"]
    txt = np.memmap(os.path.join(model_dir, "text_embed_proj.f16.bin"), np.float16, "r").reshape(-1, H)
    cod = np.fromfile(os.path.join(model_dir, "codec_embed.f16.bin"), np.float16).reshape(-1, H).astype(np.float32)
    cpe = np.fromfile(os.path.join(model_dir, "cp_codec_embed.f16.bin"), np.float16).reshape(G - 1, -1, H).astype(np.float32)
    return txt, cod, cpe


def prompt(cfg, ref, txt, cod):
    T = lambda ids: txt[np.array(ids)].astype(np.float32)
    C = lambda ids: cod[np.array(ids)]
    tok, cdc = cfg["tokens"], cfg["codec"]
    ids = ref["input_ids"]
    codec_pre = [cdc["codec_think_id"], cdc["codec_think_bos_id"], cfg["languages"][ref["language"]], cdc["codec_think_eos_id"],
                 cfg["speakers"][ref["speaker"]], cdc["codec_pad_id"], cdc["codec_bos_id"]]
    ce = C(codec_pre)
    pad, bos, eos = T([tok["tts_pad_token_id"]])[0], T([tok["tts_bos_token_id"]])[0], T([tok["tts_eos_token_id"]])[0]
    part = np.concatenate([np.tile(pad, (len(codec_pre) - 2, 1)), bos[None]], 0) + ce[:-1]
    text_ids = ids[3:-5]
    assert not ref["streaming_text"], "use the *_full references"
    pre = [T(ids[:3]), part,
           np.concatenate([T(text_ids), eos[None]], 0) + C([cdc["codec_pad_id"]] * (len(text_ids) + 1)),
           pad[None] + C([cdc["codec_bos_id"]])]
    return np.concatenate(pre, 0)[None], pad


def softmax(x, temp=0.9):
    z = x / temp
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


def kl(p, q):
    return float(np.sum(p * (np.log(p + 1e-12) - np.log(q + 1e-12))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-model", required=True)
    ap.add_argument("--model", required=True, nargs="+")
    ap.add_argument("--ref", required=True, nargs="+")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--frames", type=int, default=0, help="limit frames per reference (0 = all)")
    ap.add_argument("--cp-only", action="store_true", help="evaluate only the code predictor (talker of --ref-model)")
    ap.add_argument("--cp-late", help="with --cp-only: predictor folder used for codebooks >= --switch (mixed precision by depth)")
    ap.add_argument("--switch", type=int, default=8, help="first codebook (1..15) produced by --cp-late")
    a = ap.parse_args()

    cfg, rt, rc = load(a.ref_model, a.threads)
    txt, cod, cpe = tables(a.ref_model, cfg)
    G = cfg["num_code_groups"]; V = cfg["talker"]["vocab_size"]
    # fp32 logits for every reference, computed once
    base = {}
    for refp in a.ref:
        ref = json.load(open(refp, encoding="utf-8"))
        base[refp] = run(cfg, rt, rc, ref, txt, cod, cpe, G, a.frames)
    hid = {k: [h for _, h in v] for k, v in base.items()}
    base = {k: [l for l, _ in v] for k, v in base.items()}
    for m in a.model:
        if a.cp_only:
            ccfg = cfg["code_predictor"]
            so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
            mt, mc = None, Lm(os.path.join(m, "code_predictor.onnx"), ccfg["layers"], ccfg["kv_heads"], ccfg["head_dim"], so)
            if a.cp_late:
                mc = Mixed(mc, Lm(os.path.join(a.cp_late, "code_predictor.onnx"), ccfg["layers"], ccfg["kv_heads"], ccfg["head_dim"], so), a.switch)
        else:
            _, mt, mc = load(m, a.threads)
        kls = np.zeros(G); agree = np.zeros(G); n = 0
        for refp in a.ref:
            ref = json.load(open(refp, encoding="utf-8"))
            got = [l for l, _ in run(cfg, mt, mc, ref, txt, cod, cpe, G, a.frames, hid[refp] if a.cp_only else None)]
            for lb, lg in zip(base[refp], got):
                if a.cp_only:
                    lg = [lb[0]] + lg[1:]
                for g in range(G):
                    x, y = lb[g], lg[g]
                    if g == 0:
                        x, y = x[: V - 1024], y[: V - 1024]   # control ids are suppressed at sampling time
                    kls[g] += kl(softmax(x), softmax(y))
                    agree[g] += int(np.argmax(x) == np.argmax(y))
                n += 1
        kls /= n; agree /= n
        tag = f" + {os.path.relpath(a.cp_late)} from codebook {a.switch}" if a.cp_late else ""
        print(f"{os.path.relpath(m)}{tag}: talker KL {kls[0]:.4f} top1 {agree[0]:.3f} | predictor KL {kls[1:].mean():.4f} "
              f"top1 {agree[1:].mean():.3f} | per-codebook KL " + " ".join(f"{k:.3f}" for k in kls[1:]), flush=True)
        del mt, mc


class Mixed:
    """Two predictors sharing one KV cache: `early` for codebooks < switch, `late` from then on (head index j is
    codebook j + 1)."""
    def __init__(self, early, late, switch):
        self.early, self.late, self.switch = early, late, switch

    def reset(self):
        self.early.reset(); self.late.reset()

    def run(self, embeds, head_index=None):
        use_late = head_index is not None and head_index + 1 >= self.switch
        src, dst = (self.early, self.late) if use_late else (self.late, self.early)
        if src.len > dst.len:                       # hand the cache over
            dst.kv, dst.len = list(src.kv), src.len
        return dst.run(embeds, head_index)


def run(cfg, talker, cp, ref, txt, cod, cpe, G, max_frames, hiddens=None):
    """Teacher-forced pass; returns per frame (list of G logit vectors, talker hidden).
    With hiddens (talker outputs of an earlier pass) only the code predictor runs."""
    prefill, pad = prompt(cfg, ref, txt, cod)
    if hiddens is None:
        talker.reset()
        r = talker.run(prefill)
    out = []
    codes_all = ref["codes"][: max_frames or None]
    for step, codes in enumerate(codes_all):
        if hiddens is not None:
            r = {"logits": np.zeros((1, 1)), "hidden": hiddens[step]}
        logits = [r["logits"][0].copy()]
        cp.reset()
        cr = cp.run(np.concatenate([r["hidden"], cod[[codes[0]]]], 0)[None], 0)
        logits.append(cr["logits"][0].copy())
        for j in range(1, G - 1):
            cr = cp.run(cpe[j - 1, codes[j]][None, None], j)
            logits.append(cr["logits"][0].copy())
        out.append((logits, r["hidden"].copy()))
        if hiddens is None:
            e = cod[codes[0]] + sum(cpe[j - 1, codes[j]] for j in range(1, G)) + pad
            r = talker.run(e[None, None].astype(np.float32))
    return out


if __name__ == "__main__":
    main()
