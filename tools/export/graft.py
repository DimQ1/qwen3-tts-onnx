"""Sensitivity probe: copy a model folder and replace a subset of talker projection weights with those of another
(quantized) talker, e.g. only layers 0-6 or only down_proj, so quant_eval can attribute KL to matrix groups.

  python graft.py --base models/qwen3-tts-0.6b-cv/fp32 --donor models/exp/tk_gptq6b16ao --dst models/exp/gr_L0-6 --layers 0-6
  python graft.py ... --proj down_proj
"""
import argparse, os, shutil
import onnx
from onnx import numpy_helper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--donor", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--layers", help="a-b (inclusive)")
    ap.add_argument("--proj", nargs="*")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.layers.split("-")) if a.layers else (0, 10 ** 6)
    os.makedirs(a.dst, exist_ok=True)
    for f in os.listdir(a.base):
        if f.startswith("talker.onnx"):
            continue
        p = os.path.join(a.base, f)
        if os.path.isfile(p):
            shutil.copy2(p, a.dst)
    m = onnx.load(os.path.join(a.base, "talker.onnx"), load_external_data=True)
    d = {t.name: t for t in onnx.load(os.path.join(a.donor, "talker.onnx"), load_external_data=True).graph.initializer}
    n = 0
    for i, t in enumerate(m.graph.initializer):
        parts = t.name.split(".")
        if len(parts) < 4 or parts[0] != "layers" or not t.name.endswith(".weight"):
            continue
        layer, proj = int(parts[1]), parts[2]
        if proj not in ("qkv_proj", "o_proj", "gate_up_proj", "down_proj") or not lo <= layer <= hi or (a.proj and proj not in a.proj):
            continue
        m.graph.initializer[i].CopyFrom(numpy_helper.from_array(numpy_helper.to_array(d[t.name]), t.name))
        n += 1
    onnx.save(m, os.path.join(a.dst, "talker.onnx"), save_as_external_data=True, all_tensors_to_one_file=True,
              location="talker.onnx.data")
    print(f"{a.dst}: {n} matrices from {a.donor}")


if __name__ == "__main__":
    main()
