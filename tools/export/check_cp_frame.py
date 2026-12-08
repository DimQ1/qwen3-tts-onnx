"""Greedy parity of cp_frame.onnx (rand = 0) against the per-step code_predictor.onnx driven step by step."""
import argparse, json, os, time
import numpy as np
import onnxruntime as ort

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--frames", type=int, default=20)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--file", default="cp_frame.onnx")
a = ap.parse_args()
cfg = json.load(open(os.path.join(a.dir, "qwen3_tts_onnx.json"), encoding="utf-8"))
H = cfg["hidden_size"]; cp = cfg["code_predictor"]; V = cp["vocab_size"]; L = cp["layers"]; G = cfg["num_code_groups"]
so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
step = ort.InferenceSession(os.path.join(a.dir, "code_predictor.onnx"), so, providers=["CPUExecutionProvider"])
frame = ort.InferenceSession(os.path.join(a.dir, a.file), so, providers=["CPUExecutionProvider"])
names = [i.name for i in step.get_inputs()]
fp16 = any(i.type == "tensor(float16)" for i in step.get_inputs() if i.name.startswith("past"))
kvt = np.float16 if fp16 else np.float32
heads = np.fromfile(os.path.join(a.dir, f"cp_lm_heads.{'f16' if fp16 else 'f32'}.bin"), dtype=kvt).reshape(G - 1, H, V)
emb = np.fromfile(os.path.join(a.dir, "cp_codec_embed.f16.bin"), dtype=np.float16).reshape(G - 1, V, H).astype(np.float32)
kv_in = [i.name for i in frame.get_inputs() if i.name.startswith("kv.")]
if kv_in:
    # static KV: one buffer per layer/kind, bound as the kv.* input and as every step's present output
    shp = frame.get_inputs()[[i.name for i in frame.get_inputs()].index(kv_in[0])].shape
    bufs = {n[3:]: ort.OrtValue.ortvalue_from_numpy(np.zeros(shp, kvt)) for n in kv_in}
    io = frame.io_binding(); io.bind_output("codes"); io.bind_output("embed_sum")
    for n in kv_in: io.bind_ortvalue_input(n, bufs[n[3:]])
    for o in frame.get_outputs():
        if "/present." in o.name: io.bind_ortvalue_output(o.name, bufs[o.name.split("/present.")[1]])

def run_frame(x):
    feed = {"inputs_embeds": x, "rand": np.zeros(G - 1, np.float32), "inv_temperature": np.array([1 / 0.9], np.float32)}
    if not kv_in:
        return frame.run(["codes", "embed_sum"], feed)
    for k, v in feed.items(): io.bind_cpu_input(k, v)
    frame.run_with_iobinding(io)
    return [o.numpy() for o in io.get_outputs()[:2]]

rng = np.random.default_rng(0)
mism = 0; tstep = tframe = 0; maxd = 0
for f in range(a.frames):
    x = (rng.standard_normal((1, 2, H)) * 0.5).astype(np.float32)
    t0 = time.perf_counter()
    past = [np.zeros((1, cp["kv_heads"], 0, cp["head_dim"]), kvt) for _ in range(2 * L)]
    codes = []; inp = x; P = 0; esum = np.zeros((1, H), np.float32)
    for j in range(G - 1):
        S = inp.shape[1]
        feed = {"inputs_embeds": inp, "seqlens_k": np.array([P + S - 1], np.int32), "total_sequence_length": np.array(P + S, np.int32)}
        for i in range(L):
            feed[f"past_key_values.{i}.key"] = past[2 * i]; feed[f"past_key_values.{i}.value"] = past[2 * i + 1]
        if "lm_head_weight" in names: feed["lm_head_weight"] = heads[j]
        if "head_index" in names: feed["head_index"] = np.array(j, np.int64)
        out = step.run(None, feed)
        logits = out[0]; past = out[1:]
        c = int(np.argmax(logits)); codes.append(c)
        inp = emb[j, c][None, None, :]; esum += emb[j, c][None, :]
        P += S
    tstep += time.perf_counter() - t0
    t0 = time.perf_counter()
    fc, fe = run_frame(x)
    tframe += time.perf_counter() - t0
    mism += int((np.array(codes) != fc.astype(np.int64)).sum()); maxd = max(maxd, float(np.abs(fe - esum).max()))
print(f"{os.path.basename(a.dir)}: codes mismatch {mism}/{a.frames * (G - 1)}, max|embed_sum diff| {maxd:.2e}, "
      f"per-step {1000 * tstep / a.frames:.1f} ms/frame, frame graph {1000 * tframe / a.frames:.1f} ms/frame")
