"""Weight-only quantization of the talker / code predictor graphs to MatMulNBits (int4 or int8).

Activations stay fp32 (or fp16); accuracy_level=4 lets the CPU kernel use int8 dot-product (AVX2/AVX-VNNI) compute.
Only MatMuls with constant weights are quantized - the app-bound code predictor head stays in full precision.
"""
import argparse, os, shutil, json, glob
import onnx
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer, DefaultWeightOnlyQuantConfig


def quantize(src, dst, bits, block, acc, exclude, sym=True):
    m = onnx.load(src, load_external_data=True)
    # exclude: exact node names or substrings ("down_proj", "L2/")
    exclude = [n.name for n in m.graph.node if n.op_type == "MatMul" and any(e in n.name for e in exclude)]
    cfg = DefaultWeightOnlyQuantConfig(block_size=block, is_symmetric=sym, accuracy_level=acc, bits=bits)
    q = MatMulNBitsQuantizer(m, bits=bits, block_size=block, is_symmetric=sym, accuracy_level=acc,
                             nodes_to_exclude=exclude, algo_config=cfg)
    q.process()
    out = q.model.model
    data = os.path.basename(dst) + ".data"
    if os.path.exists(dst + ".data"):
        os.remove(dst + ".data")
    onnx.save_model(out, dst, save_as_external_data=True, all_tensors_to_one_file=True, location=data, size_threshold=1024)
    n = sum(1 for x in out.graph.node if x.op_type == "MatMulNBits")
    print(f"{os.path.basename(dst)}: {n} MatMulNBits", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--block-size", type=int, default=32)
    ap.add_argument("--accuracy-level", type=int, default=4)
    ap.add_argument("--keep-lm-head", action="store_true", help="leave the talker codec head unquantized")
    ap.add_argument("--exclude", nargs="*", default=[], help="node-name substrings to keep in float")
    ap.add_argument("--graphs", nargs="*", default=["talker.onnx", "code_predictor.onnx"],
                    help="graphs to quantize; the others are copied unchanged")
    ap.add_argument("--asym", action="store_true")
    ap.add_argument("--no-copy-other", action="store_true", help="do not copy graphs outside --graphs (experiments)")
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    ex = (["lm_head/MatMul"] if a.keep_lm_head else []) + a.exclude
    for g in ["talker.onnx", "code_predictor.onnx"]:
        if g not in a.graphs:
            if a.no_copy_other:
                continue
            for f in (g, g + ".data"):
                shutil.copy(os.path.join(a.src, f), os.path.join(a.dst, f))
            continue
        quantize(os.path.join(a.src, g), os.path.join(a.dst, g), a.bits, a.block_size, a.accuracy_level,
                 ex + (["lm_head/MatMul"] if g == "code_predictor.onnx" else []), sym=not a.asym)
    for f in os.listdir(a.src):
        if f.endswith(".onnx") or f.endswith(".onnx.data"):
            continue
        shutil.copy(os.path.join(a.src, f), os.path.join(a.dst, f))
    p = os.path.join(a.dst, "qwen3_tts_onnx.json")
    cfg = json.load(open(p, encoding="utf-8"))
    cfg["precision"] = f"{cfg['precision']}-int{a.bits}-b{a.block_size}"
    json.dump(cfg, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
