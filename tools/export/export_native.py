"""Exports the talker and code predictor for the native C# CPU engine (src/Qwen3Tts.Onnx/Native).

Weights are weight-only int8 with one fp16 scale per 16 or 32 input rows of each output column (block along K);
activations stay fp32 in the C# kernel, so nothing like MatMulNBits accuracy_level 4 (int8 activations) is
involved and no SmoothQuant is needed: the source is the plain fp32 ONNX export.

Matrix layout ("Q8"), for y = x . W with W [K, N]:
  [N/32 column groups][K/32 row blocks] tiles: 32 rows x 32 columns int8 (row-major, 1024 B), then the 32 column
  scales of each block of rows in the tile as fp16 (64 B per block: 1088 B per tile at block 32, 1152 B at 16). A thread owns whole column groups and streams its
  tiles front to back. Scales are kept >= 2^-14 so they are normal fp16 numbers (the kernel converts them
  with integer ops).

File (little-endian): 'Q3N1', int32 version, int32 H, layers, heads, kv_heads, head_dim, inter, head_count,
head_vocab, head_kind (0 = one fp32 [H, V] head, 1 = head_count Q8 heads), float eps, float rope_theta, then per
layer: f32 in_norm[H], q_norm[hd], k_norm[hd], post_norm[H], Q8 qkv, o, gate_up, down; f32 final norm[H]; heads.
Each Q8 matrix is int32 K, int32 N, int32 block, then its tiles.

  python export_native.py --src models/qwen3-tts-0.6b-cv/fp32 --hf hf/Qwen3-TTS-12Hz-0.6B-CustomVoice \
      --dst models/qwen3-tts-0.6b-cv/q8
"""
import argparse, json, os, shutil, struct
import numpy as np
import onnx
from onnx import numpy_helper

MIN_SCALE = 6.2e-5   # smallest normal fp16 is 6.10e-5


def quant_blocks(w, block, bits=8):
    """W [K, N] -> (int8 q [K//block, block, N], fp16 scales [K//block, N]); dequantized = q * scale.
    bits < 8 rounds to that many bits (levels -(2^(b-1)-1) .. 2^(b-1)-1), still stored as int8."""
    K, N = w.shape
    qmax = 2 ** (bits - 1) - 1
    wb = w.reshape(K // block, block, N)
    s = np.maximum(np.abs(wb).max(axis=1) / qmax, MIN_SCALE).astype(np.float16)
    q = np.clip(np.round(wb / s.astype(np.float32)[:, None, :]), -qmax, qmax).astype(np.int8)
    return q, s


LEVELS = {}   # --levels: weight name -> exact (int8 levels [K//block, block, N], fp16 scales) from gptq.py


def levels_for(name, w, block, bits):
    if name in LEVELS:
        lv, s, (b, blk) = LEVELS[name], LEVELS[name + ".scale"], LEVELS[name + ".bits"]
        assert (b, blk) == (bits, block), f"{name}: levels are {b}-bit block {blk}, export wants {bits}-bit block {block}"
        K, N = w.shape
        return lv.reshape(K // block, block, N), s
    return quant_blocks(w.astype(np.float32), block, bits)


def fake_quant(w, block):
    q, s = quant_blocks(w, block)
    return (q.astype(np.float32) * s.astype(np.float32)[:, None, :]).reshape(w.shape)


PAIRS = False   # --layout pairs: tile bytes ordered [row pair][column][2] for the int16-activation kernel (vpmaddwd)


def pair_rows(t):
    """[..., 32 rows, 32 cols] -> same shape, bytes reordered as [16 row pairs][32 cols][2] (flag 1 << 16 in the header)."""
    if not PAIRS:
        return t
    sh = t.shape
    return np.ascontiguousarray(t.reshape(sh[:-2] + (16, 2, 32)).swapaxes(-1, -2)).reshape(sh)


QUADS = False   # --layout quads: packed (6/4-bit) predictor tiles ordered [8 row quads][32 cols][4] for the int8-activation kernel


def quad_rows(t):
    """[..., 32 rows, 32 cols] -> same shape, bytes reordered as [8 row quads][32 cols][4 rows] (flag 1 << 17)."""
    sh = t.shape
    return np.ascontiguousarray(t.reshape(sh[:-2] + (8, 4, 32)).swapaxes(-1, -2)).reshape(sh)


def pack_quads(w, block, bits, name=None):
    """4/5/6-bit predictor tiles for the int8-activation kernel (header flag 1 << 17). Levels u = q + qmax are
    reordered into [8 row quads][32 cols][4 rows] = 32 vectors of 32 bytes (vector r = 4 * quad + column group), then
    stored in planes that unpack in registers:
      nibbles: 16 chunks of 32 B, chunk 4P + j = vector 8P + j (low nibbles) | vector 8P + 4 + j (high nibbles),
               i.e. the same column group j of quads 2P and 2P + 1, which the kernel multiplies together;
      6-bit:   8 chunks of 32 B, chunk 2P + i holds bits 4-5 of vectors 4(2P + i) + j at bits 2j..2j+1;
      5-bit:   4 chunks of 32 B, chunk P holds bit 4 of vector 4(2P + i) + j at bit 4i + j;
    then the fp16 scales."""
    K, N = w.shape
    assert K % 32 == 0 and N % 32 == 0 and block in (16, 32) and bits in (4, 5, 6), (K, N, block, bits)
    qmax = 2 ** (bits - 1) - 1
    q, s = levels_for(name, w, block, bits)
    KB, G, sg = K // 32, N // 32, 32 // block
    u = quad_rows((q.reshape(KB, 32, G, 32).transpose(2, 0, 1, 3).astype(np.int16) + qmax).astype(np.uint8))
    R = u.reshape(G, KB, 32, 32)                                                  # [G, KB, vector, byte]
    lo = np.stack([R[:, :, 8 * P + j] for P in range(4) for j in range(4)], 2)
    hi = np.stack([R[:, :, 8 * P + 4 + j] for P in range(4) for j in range(4)], 2)
    planes = [((lo & 0x0F) | ((hi & 0x0F) << 4)).astype(np.uint8)]               # [G, KB, 16, 32]
    if bits == 6:
        top = np.zeros((G, KB, 8, 32), np.uint8)
        for P in range(4):
            for i in range(2):
                for j in range(4):
                    top[:, :, 2 * P + i] |= ((R[:, :, 4 * (2 * P + i) + j] >> 4) & 3) << (2 * j)
        planes.append(top)
    elif bits == 5:
        top = np.zeros((G, KB, 4, 32), np.uint8)
        for P in range(4):
            for i in range(2):
                for j in range(4):
                    top[:, :, P] |= ((R[:, :, 4 * (2 * P + i) + j] >> 4) & 1) << (4 * i + j)
        planes.append(top)
    wb = {4: 512, 5: 640, 6: 768}[bits]
    sc = s.reshape(KB, sg, G, 32).transpose(2, 0, 1, 3)
    out = np.empty((G, KB, wb + 64 * sg), np.uint8)
    out[:, :, :wb] = np.concatenate([p.reshape(G, KB, -1) for p in planes], 2)
    out[:, :, wb:] = np.ascontiguousarray(sc).view(np.uint8).reshape(G, KB, 64 * sg)
    return struct.pack("<iii", K, N, block | (bits << 8) | (1 << 17)) + out.tobytes()

def pack_q8(w, block, bits=8, name=None):
    K, N = w.shape
    assert K % 32 == 0 and N % 32 == 0 and block in (16, 32), (K, N, block)
    q, s = levels_for(name, w, block, bits)
    KB, G, sg = K // 32, N // 32, 32 // block
    tiles = pair_rows(q.reshape(KB, 32, G, 32).transpose(2, 0, 1, 3))   # [G, KB, 32 rows, 32 cols]
    sc = s.reshape(KB, sg, G, 32).transpose(2, 0, 1, 3)                  # [G, KB, scale rows, 32]
    out = np.empty((G, KB, 1024 + 64 * sg), np.uint8)
    out[:, :, :1024] = np.ascontiguousarray(tiles).view(np.uint8).reshape(G, KB, 1024)
    out[:, :, 1024:] = np.ascontiguousarray(sc).view(np.uint8).reshape(G, KB, 64 * sg)
    return struct.pack("<iii", K, N, block | (PAIRS << 16)) + out.tobytes()


def pack_q6(w, block, name=None):
    """6-bit tiles (Q8Matrix bits 6): u = q + 31 in [0, 62]; per tile 32 rows x 16 B nibbles (byte j: column j low,
    column j + 16 high), 32 rows x 8 B top bits (qword-wise: byte j holds column 8k + j at bits 2k), then the scales."""
    K, N = w.shape
    assert K % 32 == 0 and N % 32 == 0 and block in (16, 32), (K, N, block)
    q, s = levels_for(name, w, block, 6)
    KB, G, sg = K // 32, N // 32, 32 // block
    u = (q.reshape(KB, 32, G, 32).transpose(2, 0, 1, 3).astype(np.int16) + 31).astype(np.uint8)   # [G, KB, 32, 32]
    u = pair_rows(u)
    nib = (u[..., :16] & 0x0F) | ((u[..., 16:] & 0x0F) << 4)                                       # [G, KB, 32, 16]
    top = (u >> 4) & 0x03
    hb = np.zeros(u.shape[:3] + (8,), np.uint8)
    for k in range(4):
        hb |= top[..., 8 * k:8 * k + 8] << (2 * k)
    sc = s.reshape(KB, sg, G, 32).transpose(2, 0, 1, 3)
    out = np.empty((G, KB, 768 + 64 * sg), np.uint8)
    out[:, :, :512] = nib.reshape(G, KB, 512)
    out[:, :, 512:768] = hb.reshape(G, KB, 256)
    out[:, :, 768:] = np.ascontiguousarray(sc).view(np.uint8).reshape(G, KB, 64 * sg)
    return struct.pack("<iii", K, N, block | (6 << 8) | (PAIRS << 16)) + out.tobytes()


def write_lm(path, onnx_path, cfg, heads, head_kind, block, bits=8, packed=True):
    m = onnx.load(onnx_path, load_external_data=True)
    w = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    H, L = cfg["hidden_size"], cfg["num_hidden_layers"]
    f32 = lambda a: np.ascontiguousarray(a, np.float32).tobytes()
    with open(path, "wb") as f:
        f.write(b"Q3N1")
        f.write(struct.pack("<10i", 2, H, L, cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"],
                            cfg["intermediate_size"], len(heads), heads[0].shape[1], head_kind))
        f.write(struct.pack("<ff", cfg["rms_norm_eps"], cfg["rope_theta"]))
        for i in range(L):
            p = f"layers.{i}."
            for n in ("input_layernorm", "q_norm", "k_norm", "post_attention_layernorm"):
                k = p + n + ".weight"
                f.write(f32(LEVELS[k] if k in LEVELS else w[k]))     # gptq.py --smooth moves scales into the norms
            for n in ("qkv_proj", "o_proj", "gate_up_proj", "down_proj"):
                k = p + n + ".weight"
                mb = int(LEVELS[k + ".bits"][0]) if k in LEVELS else bits     # GPTQ levels carry per-matrix bits (--bits-map)
                if QUADS and mb in (4, 5, 6):
                    f.write(pack_quads(w[k], block, mb, k))
                else:
                    f.write(pack_q6(w[k], block, k) if mb == 6 and packed else pack_q8(w[k], block, mb, k))
        f.write(f32(w["norm.weight"]))
        for h in heads:
            f.write(f32(h) if head_kind == 0 else pack_q8(h, block))
    print(f"{path}: {os.path.getsize(path) / 1e6:.0f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="fp32 ONNX model folder (build_lm_onnx.py --dtype fp32 --head-mode input)")
    ap.add_argument("--hf", required=True, help="HF Qwen3-TTS folder (config.json)")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--talker-block", type=int, default=16, help="rows per scale in the talker (16: KL 0.0006 vs 0.0015 at 32)")
    ap.add_argument("--cp-block", type=int, default=32)
    ap.add_argument("--cp-bits", type=int, default=8, help="predictor body bits (heads stay 8-bit): 6 is packed (24 B per tile row), other values are rounded and stored as int8")
    ap.add_argument("--int8-container", action="store_true", help="store 6-bit levels as int8 (reference for the packed kernel)")
    ap.add_argument("--layout", choices=["rows", "pairs", "quads"], default="rows",
                    help="pairs: row-pair tiles for the int16-activation kernel; quads: pairs for 8-bit matrices and "
                         "row-quad tiles with int8 activations for the 6/4-bit predictor body")
    ap.add_argument("--levels", help="code_predictor.levels.npz from gptq.py: exact predictor levels and scales instead of rounding")
    ap.add_argument("--talker-bits", type=int, default=8, help="talker body bits: 8, or 6/5/4 with --layout quads (int8-activation kernel)")
    ap.add_argument("--talker-levels", help="talker.levels.npz from gptq.py --graph talker")
    a = ap.parse_args()
    global PAIRS
    PAIRS = a.layout in ("pairs", "quads")
    os.makedirs(a.dst, exist_ok=True)
    tc = json.load(open(os.path.join(a.hf, "config.json"), encoding="utf-8"))["talker_config"]
    cc = tc["code_predictor_config"]
    G = tc["num_code_groups"]
    # talker: its codec head stays fp32 (12.6 MB; it decides the end of speech)
    m = onnx.load(os.path.join(a.src, "talker.onnx"), load_external_data=True)
    head = next(numpy_helper.to_array(i) for i in m.graph.initializer if i.name == "lm_head.weight")
    del m
    global QUADS
    QUADS = a.layout == "quads"
    assert a.talker_bits == 8 or QUADS, "a talker below 8 bits needs --layout quads"
    if a.talker_levels:   # the talker's and the predictor's weights have the same names: one set at a time
        LEVELS.update(dict(np.load(a.talker_levels)))
    write_lm(os.path.join(a.dst, "talker.q8.bin"), os.path.join(a.src, "talker.onnx"), tc, [head], 0, a.talker_block, a.talker_bits)
    LEVELS.clear()
    heads = np.fromfile(os.path.join(a.src, "cp_lm_heads.f32.bin"), np.float32).reshape(G - 1, cc["hidden_size"], -1)
    if a.levels:
        LEVELS.update(dict(np.load(a.levels)))
    write_lm(os.path.join(a.dst, "code_predictor.q8.bin"), os.path.join(a.src, "code_predictor.onnx"), cc, list(heads), 1, a.cp_block, a.cp_bits, not a.int8_container)
    for f in os.listdir(a.src):
        if f.endswith(".bin") and f.startswith(("text_embed", "codec_embed", "cp_codec_embed")) or f.endswith((".json", ".txt")):
            shutil.copy2(os.path.join(a.src, f), a.dst)
    rc_path = os.path.join(a.dst, "qwen3_tts_onnx.json")
    rc = json.load(open(rc_path, encoding="utf-8"))
    if a.cp_bits < 8:
        rc["precision"] = (f"q{a.cp_bits}: native CPU, int8 talker (block {a.talker_block}), {a.cp_bits}-bit predictor (block {a.cp_block}"
                           + (", int8 container" if a.int8_container else ", packed") + "), fp16 scales, fp32 activations")
    else:
        rc["precision"] = f"q8: native CPU, int8 weights (talker block {a.talker_block}, predictor block {a.cp_block}, fp16 scales), fp32 activations"
    if a.talker_bits < 8:
        rc["precision"] = rc["precision"].replace("int8 talker", f"{a.talker_bits}-bit talker").replace("q8:", f"q{a.cp_bits}:")
    if QUADS:
        rc["precision"] = rc["precision"].replace("fp32 activations", ("row-quad tiles" if a.talker_bits < 8 else "row-pair talker tiles (int16 activations), row-quad predictor tiles")
                                                  + " (int8 activations per 32-block in single-token steps)")
    elif PAIRS:
        rc["precision"] = rc["precision"].replace("fp32 activations", "row-pair tiles (int16 activations per 32-block in single-token steps)")
    if a.levels or a.talker_levels:
        rc["precision"] += ", GPTQ levels (" + ", ".join(n for n, v in (("talker", a.talker_levels), ("predictor", a.levels)) if v) + ")"
    rc["engine"] = "native"
    json.dump(rc, open(rc_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
