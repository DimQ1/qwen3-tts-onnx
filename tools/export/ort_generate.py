"""Greedy Qwen3-TTS generation with the exported ONNX graphs (Python ORT, CPU) - parity check against ref_generate.py."""
import argparse, json, os, time
import numpy as np
import onnxruntime as ort


class Lm:
    def __init__(self, path, layers, kv_heads, head_dim, so):
        self.s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.layers, self.kvh, self.hd = layers, kv_heads, head_dim
        self.kv_type = np.float16 if "float16" in self.s.get_inputs()[1].type else np.float32
        self.heads = None
        if any(i.name == "lm_head_weight" for i in self.s.get_inputs()):
            d = os.path.dirname(path)
            f = "cp_lm_heads.f16.bin" if self.kv_type == np.float16 else "cp_lm_heads.f32.bin"
            h = np.fromfile(os.path.join(d, f), self.kv_type)
            self.heads = h.reshape(15, -1, h.size // 15 // 1024 if False else 2048)
            self.heads = np.ascontiguousarray(self.heads.reshape(15, -1, 2048))
        self.reset()

    def reset(self):
        self.kv = [np.zeros((1, self.kvh, 0, self.hd), self.kv_type) for _ in range(2 * self.layers)]
        self.len = 0

    def run(self, embeds, head_index=None):
        S = embeds.shape[1]
        total = self.len + S
        feed = {"inputs_embeds": embeds.astype(np.float32), "seqlens_k": np.array([total - 1], np.int32),
                "total_sequence_length": np.array(total, np.int32)}
        for i in range(self.layers):
            feed[f"past_key_values.{i}.key"] = self.kv[2 * i]
            feed[f"past_key_values.{i}.value"] = self.kv[2 * i + 1]
        if head_index is not None:
            if self.heads is not None:
                feed["lm_head_weight"] = self.heads[head_index]
            else:
                feed["head_index"] = np.array(head_index, np.int64)
        out = self.s.run(None, feed)
        names = [o.name for o in self.s.get_outputs()]
        res = dict(zip(names, out))
        for i in range(self.layers):
            self.kv[2 * i] = res[f"present.{i}.key"]; self.kv[2 * i + 1] = res[f"present.{i}.value"]
        self.len = total
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", required=True, help="ref_*.json from ref_generate.py")
    ap.add_argument("--max-frames", type=int, default=600)
    ap.add_argument("--teacher-force", action="store_true", help="feed reference codes; report per-codebook top-1 agreement")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.model, "qwen3_tts_onnx.json"), encoding="utf-8"))
    ref = json.load(open(a.ref, encoding="utf-8"))
    H = cfg["hidden_size"]; G = cfg["num_code_groups"]
    txt = np.memmap(os.path.join(a.model, "text_embed_proj.f16.bin"), np.float16, "r").reshape(-1, H)
    cod = np.fromfile(os.path.join(a.model, "codec_embed.f16.bin"), np.float16).reshape(-1, H).astype(np.float32)
    cpe = np.fromfile(os.path.join(a.model, "cp_codec_embed.f16.bin"), np.float16).reshape(G - 1, -1, H).astype(np.float32)
    T = lambda ids: txt[np.array(ids)].astype(np.float32)
    C = lambda ids: cod[np.array(ids)]
    so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = os.cpu_count() // 2
    tc, cc = cfg["talker"], cfg["code_predictor"]
    talker = Lm(os.path.join(a.model, "talker.onnx"), tc["layers"], tc["kv_heads"], tc["head_dim"], so)
    cp = Lm(os.path.join(a.model, "code_predictor.onnx"), cc["layers"], cc["kv_heads"], cc["head_dim"], so)
    tok, cdc = cfg["tokens"], cfg["codec"]
    ids = ref["input_ids"]
    lang = cfg["languages"][ref["language"]]
    spk = cfg["speakers"][ref["speaker"]]
    codec_pre = [cdc["codec_think_id"], cdc["codec_think_bos_id"], lang, cdc["codec_think_eos_id"], spk, cdc["codec_pad_id"], cdc["codec_bos_id"]]
    ce = C(codec_pre)
    pad, bos, eos = T([tok["tts_pad_token_id"]])[0], T([tok["tts_bos_token_id"]])[0], T([tok["tts_eos_token_id"]])[0]
    role = T(ids[:3])
    part = np.concatenate([np.tile(pad, (len(codec_pre) - 2, 1)), bos[None]], 0) + ce[:-1]
    pre = [role, part]
    text_ids = ids[3:-5]
    if ref["streaming_text"]:
        pre.append(T(ids[3:4]) + ce[-1:])
        trailing = np.concatenate([T(ids[4:-5]), eos[None]], 0)
    else:
        pre.append(np.concatenate([T(text_ids), eos[None]], 0) + C([cdc["codec_pad_id"]] * (len(text_ids) + 1)))
        pre.append(pad[None] + C([cdc["codec_bos_id"]]))
        trailing = pad[None]
    prefill = np.concatenate(pre, 0)[None]
    t0 = time.time()
    r = talker.run(prefill)
    first = None
    frames = []
    V = tc["vocab_size"]
    refc = np.array(ref["codes"])
    agree = np.zeros((0, G))
    if a.teacher_force:
        a.max_frames = len(refc)
    for step in range(a.max_frames):
        logits = r["logits"][0].copy()
        for t in set(f[0] for f in frames):
            logits[t] = logits[t] * 1.05 if logits[t] < 0 else logits[t] / 1.05
        logits[V - 1024:] = np.where(np.arange(V - 1024, V) == cdc["codec_eos_token_id"], logits[V - 1024:], -np.inf)
        if len(frames) < 2:
            logits[cdc["codec_eos_token_id"]] = -np.inf
        c0 = int(np.argmax(logits))
        if a.teacher_force:
            pred = [c0]
            c0 = int(refc[step][0])
        elif c0 == cdc["codec_eos_token_id"]:
            break
        cp.reset()
        cr = cp.run(np.concatenate([r["hidden"], C([c0])], 0)[None], 0)
        codes = [c0, int(np.argmax(cr["logits"][0]))]
        if a.teacher_force:
            pred.append(codes[1]); codes[1] = int(refc[step][1])
        for j in range(1, G - 1):
            cr = cp.run(cpe[j - 1, codes[-1]][None, None], j)
            codes.append(int(np.argmax(cr["logits"][0])))
            if a.teacher_force:
                pred.append(codes[-1]); codes[-1] = int(refc[step][j + 1])
        if a.teacher_force:
            agree = np.vstack([agree, (np.array(pred) == refc[step])[None]])
        frames.append(codes)
        if first is None:
            first = time.time() - t0
        e = C([c0])[0] + sum(cpe[j - 1, codes[j]] for j in range(1, G))
        e = e + (trailing[step] if step < len(trailing) else pad)
        r = talker.run(e[None, None])
    el = time.time() - t0
    if a.teacher_force:
        pc = agree.mean(0)
        print("teacher-forced top-1 agreement per codebook:", " ".join(f"{x:.2f}" for x in pc), f"| cb0={pc[0]:.3f} all={pc.mean():.3f}")
    got = np.array(frames)
    n = min(len(refc), len(got))
    match = (refc[:n] == got[:n]).mean() if n else 0
    first_div = next((i for i in range(n) if not (refc[i] == got[i]).all()), None)
    print(f"frames ort={len(got)} ref={len(refc)} token-match={match:.4f} first-diverging-frame={first_div} "
          f"gen={el:.2f}s first-frame={first:.3f}s audio={len(got)*0.08:.2f}s RTF={el/(len(got)*0.08):.3f}")
    np.save(os.path.splitext(a.ref)[0].replace("ref_", "ort_") + ".npy", got)


if __name__ == "__main__":
    main()
