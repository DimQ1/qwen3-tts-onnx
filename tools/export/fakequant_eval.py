"""Quality of weight-only int8 with one scale per output channel and fp32 activations (no MatMulNBits blocks).

Rounds every linear weight W [K, N] of the fp32 talker / code predictor to int8 with scale max|W[:, n]| / 127 and
writes it back dequantized, so quant_eval.py measures exactly what a weight-only int8 GEMV kernel would compute.
--heads also rounds the 15 code-predictor heads (cp_lm_heads.f32.bin) the same way.

  python fakequant_eval.py --src models/qwen3-tts-0.6b-cv/fp32 --dst models/exp/wq8 [--bits 8] [--heads]
"""
import argparse, os, shutil
import numpy as np
import onnx
from onnx import numpy_helper

PROJ = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")


BLOCK = 0


def fq(w, bits):
    """Symmetric round to `bits` with one scale per output channel, or per BLOCK input rows of each channel."""
    q = 2 ** (bits - 1) - 1
    K, N = w.shape
    b = BLOCK or K
    wb = w.reshape(K // b, b, N)
    s = np.abs(wb).max(axis=1, keepdims=True) / q
    s = np.maximum(s, 6.2e-5).astype(np.float16).astype(np.float32)   # fp16 scales, kept normal (as export_native.py)
    return (np.clip(np.round(wb / s), -q, q) * s).reshape(K, N).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--heads", action="store_true")
    ap.add_argument("--block", type=int, default=0, help="input rows per scale (0 = one scale per output channel)")
    ap.add_argument("--only", choices=["talker", "code_predictor"], help="round only this graph")
    ap.add_argument("--proj", nargs="+", default=list(PROJ), help="round only these projections (mixed precision experiments)")
    ap.add_argument("--talker-block", type=int, default=0, help="block for the talker only (export_native.py default: 16)")
    a = ap.parse_args()
    global BLOCK
    BLOCK = a.block
    os.makedirs(a.dst, exist_ok=True)
    for f in os.listdir(a.src):
        if not f.endswith((".onnx", ".onnx.data")):
            shutil.copy2(os.path.join(a.src, f), a.dst)
    for name in ("talker.onnx", "code_predictor.onnx"):
        BLOCK = a.talker_block if name == "talker.onnx" and a.talker_block else a.block
        m = onnx.load(os.path.join(a.src, name), load_external_data=True)
        n = 0
        for i, t in enumerate(m.graph.initializer):
            if any(p in t.name for p in a.proj) and t.name.endswith(".weight") and (a.only is None or a.only + ".onnx" == name):
                m.graph.initializer[i].CopyFrom(numpy_helper.from_array(fq(numpy_helper.to_array(t), a.bits), t.name))
                n += 1
        onnx.save(m, os.path.join(a.dst, name), save_as_external_data=True, all_tensors_to_one_file=True,
                  location=name + ".data")
        print(f"{name}: {n} weights rounded to int{a.bits} per output channel")
    if a.heads:
        p = os.path.join(a.dst, "cp_lm_heads.f32.bin")
        h = np.fromfile(p, np.float32)
        G = 15; H = 1024; V = h.size // (G * H)
        h = h.reshape(G, H, V)
        np.stack([fq(h[j], a.bits) for j in range(G)]).tofile(p)
        print("cp heads rounded")


if __name__ == "__main__":
    main()
