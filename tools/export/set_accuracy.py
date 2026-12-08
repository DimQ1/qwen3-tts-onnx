"""Copy a MatMulNBits model folder and change accuracy_level of selected nodes (no re-quantization).

accuracy_level 4 quantizes the activations to int8 per block as well (int8 x int8 dot products); 1/0 keep them
in fp32 (weight-only quantization).

  python set_accuracy.py --src models/.../int8 --dst models/exp/int8-acc1 --acc 1 [--only down_proj]
"""
import argparse, os, shutil
import onnx

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dst", required=True)
ap.add_argument("--acc", type=int, required=True)
ap.add_argument("--only", nargs="*", default=[], help="substrings of node names to change (default: all MatMulNBits)")
ap.add_argument("--graphs", nargs="*", default=["talker.onnx", "code_predictor.onnx"])
a = ap.parse_args()
os.makedirs(a.dst, exist_ok=True)
for f in os.listdir(a.src):
    if not f.endswith((".onnx", ".onnx.data")):
        shutil.copy2(os.path.join(a.src, f), os.path.join(a.dst, f))
for g in ["talker.onnx", "code_predictor.onnx"]:
    m = onnx.load(os.path.join(a.src, g))
    n = 0
    if g in a.graphs:
        for node in m.graph.node:
            if node.op_type == "MatMulNBits" and (not a.only or any(s in node.name for s in a.only)):
                for at in node.attribute:
                    if at.name == "accuracy_level":
                        at.i = a.acc; n += 1
    p = os.path.join(a.dst, g)
    if os.path.exists(p + ".data"):
        os.remove(p + ".data")
    onnx.save_model(m, p, save_as_external_data=True, all_tensors_to_one_file=True, location=g + ".data", size_threshold=1024)
    print(f"{g}: accuracy_level={a.acc} on {n} nodes")
