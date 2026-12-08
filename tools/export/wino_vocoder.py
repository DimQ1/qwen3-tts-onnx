"""codec_post_stream_wino.onnx: the streaming vocoder with its k=7 convolutions computed by Winograd F(m, 7).

Every Conv with kernel 7, group 1 and no padding (its input is Concat(state tail, chunk)) is replaced by
winograd.wino_conv_any: F(4, 7) (10 multiplies per 4 outputs instead of 28), F(6, 7) for the 96-channel stage, and
a polyphase split for dilations 3 and 9. The result equals the convolution up to fp32 rounding (~100 dB per conv).
Measured on ORT CPU with 2 threads at chunk 8 (winograd.py): x1.4-2.4 per conv. One case is left alone: 768
channels with dilation 9 (32 outputs per phase per chunk; padding makes it slower).

  python wino_vocoder.py --src models/codec-12hz/codec_post_stream_snake.onnx --dst models/codec-12hz/codec_post_stream_wino.onnx
"""
import argparse, os
import onnx
from onnx import numpy_helper

from winograd import wino_conv_any


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--m", type=int, default=4, help="outputs per tile (F(m, 7)); the 96-channel stage uses --m-last")
    ap.add_argument("--m-last", type=int, default=6)
    ap.add_argument("--min-channels", type=int, default=0, help="leave convolutions with fewer input channels alone "
                    "(high-rate stages: their transformed tensors exceed L3 and the extra DRAM traffic slows the LM)")
    a = ap.parse_args()
    m = onnx.load(a.src, load_external_data=True)
    inits = {t.name: t for t in m.graph.initializer}
    used_elsewhere = lambda name, skip: any(name in n.input for n in m.graph.node if n is not skip)
    new_nodes, new_inits, drop, count = [], [], set(), 0
    for node in m.graph.node:
        attrs = {x.name: onnx.helper.get_attribute_value(x) for x in node.attribute}
        if (node.op_type == "Conv" and attrs.get("kernel_shape") == [7] and attrs.get("group", 1) == 1
                and not any(attrs.get("pads", [0, 0])) and attrs.get("strides", [1]) == [1] and node.input[1] in inits):
            w = numpy_helper.to_array(inits[node.input[1]])
            b = numpy_helper.to_array(inits[node.input[2]]) if len(node.input) > 2 and node.input[2] else None
            d = attrs.get("dilations", [1])[0]
            co, ci, _ = w.shape
            if not (d >= 9 and ci >= 768) and ci >= a.min_channels:
                mm = a.m_last if co <= 96 and ci <= 96 else a.m
                nodes, extra = wino_conv_any(node.name + "/wino", node.input[0], w, b, d, mm, node.output[0])
                new_nodes += nodes; new_inits += extra; count += 1
                drop.update(i for i in node.input[1:] if i and not used_elsewhere(i, node))
                print(f"  {node.name}: {co}x{ci}x7 dilation {d} -> F({mm},7)")
                continue
        new_nodes.append(node)
    del m.graph.node[:]
    m.graph.node.extend(new_nodes)
    keep = [t for t in m.graph.initializer if t.name not in drop]
    del m.graph.initializer[:]
    m.graph.initializer.extend(keep + new_inits)
    data = os.path.basename(a.dst) + ".data"
    if os.path.exists(os.path.join(os.path.dirname(a.dst), data)):
        os.remove(os.path.join(os.path.dirname(a.dst), data))
    onnx.save(m, a.dst, save_as_external_data=True, all_tensors_to_one_file=True, location=data)
    print(f"{a.dst}: {count} convolutions as Winograd")


if __name__ == "__main__":
    main()
