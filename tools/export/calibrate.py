"""Per-channel activation absmax at every quantized MatMul input of the fp32 graphs (SmoothQuant calibration).

Runs the fp32 talker and code predictor teacher-forced on reference utterances and records, per layer i,
max |x| over all positions for each input channel of:
  qkv  = L{i}/in_norm output        (qkv_proj input)
  o    = L{i}/attn/out               (o_proj input)
  gu   = L{i}/post_norm output       (gate_up_proj input)
  down = L{i}/gate_mul output        (down_proj input)

  python calibrate.py --model models/qwen3-tts-0.6b-cv/fp32 --ref results/reference/ref_*_full.json --out act_stats.npz
"""
import argparse, json, os, sys
import numpy as np
import onnx
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ort_generate import Lm  # noqa: E402
from quant_eval import tables, run  # noqa: E402

KINDS = {"qkv": "L{i}/in_norm/out0", "o": "L{i}/attn/out", "gu": "L{i}/post_norm/out0", "down": "L{i}/gate_mul/out0"}


def calib_model(path, layers):
    """Copy of the graph that also outputs the four MatMul inputs of every layer (same external data file)."""
    m = onnx.load(path, load_external_data=False)
    have = {o for n in m.graph.node for o in n.output}
    names = {}
    for i in range(layers):
        for k, pat in KINDS.items():
            t = pat.format(i=i)
            assert t in have, t
            m.graph.output.append(onnx.helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None))
            names[(i, k)] = t
    out = path.replace(".onnx", ".calib.onnx")
    onnx.save_model(m, out)
    return out, names


class Recorder(Lm):
    def __init__(self, path, layers, kvh, hd, so):
        cpath, self.names = calib_model(path, layers)
        super().__init__(cpath, layers, kvh, hd, so)
        self.path = cpath
        self.stats = {}

    def run(self, embeds, head_index=None):
        res = super().run(embeds, head_index)
        for key, t in self.names.items():
            v = np.abs(res[t]).reshape(-1, res[t].shape[-1]).max(0)
            self.stats[key] = v if key not in self.stats else np.maximum(self.stats[key], v)
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="fp32 model folder (unsmoothed)")
    ap.add_argument("--ref", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.model, "qwen3_tts_onnx.json"), encoding="utf-8"))
    so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.intra_op_num_threads = os.cpu_count() // 2
    tc, cc = cfg["talker"], cfg["code_predictor"]
    t = Recorder(os.path.join(a.model, "talker.onnx"), tc["layers"], tc["kv_heads"], tc["head_dim"], so)
    c = Recorder(os.path.join(a.model, "code_predictor.onnx"), cc["layers"], cc["kv_heads"], cc["head_dim"], so)
    txt, cod, cpe = tables(a.model, cfg)
    for refp in a.ref:
        ref = json.load(open(refp, encoding="utf-8"))
        run(cfg, t, c, ref, txt, cod, cpe, cfg["num_code_groups"], 0)
        print("calibrated on", os.path.basename(refp), flush=True)
    out = {}
    for prefix, r in (("talker", t), ("cp", c)):
        for (i, k), v in r.stats.items():
            out[f"{prefix}.{i}.{k}"] = v.astype(np.float32)
        os.remove(r.path)
    np.savez(a.out, **out)
    for prefix in ("talker", "cp"):
        for k in KINDS:
            vals = [out[n] for n in out if n.startswith(prefix + ".") and n.endswith("." + k)]
            mx = np.array([v.max() for v in vals]); med = np.array([np.median(v) for v in vals])
            print(f"{prefix:6s} {k:4s}: max {mx.max():9.1f}  max/median ratio per layer up to {np.max(mx / med):8.1f}")


if __name__ == "__main__":
    main()
