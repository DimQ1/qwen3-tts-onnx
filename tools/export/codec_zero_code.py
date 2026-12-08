"""Appends a zero row (code 2048) to the residual codebook tables of the codec decoders, in place.

With fewer codebooks (TtsRequest.Codebooks < 16) the engine sends code 2048 for the codebooks it did not
generate; the decoder sums the residual embeddings, so a zero row leaves those codebooks out. Codes 0..2047
decode exactly as before. Safe to run twice (tables that already have 2049 rows are left alone).

    python tools/export/codec_zero_code.py models/codec-12hz/codec_pre.onnx models/codec-12hz/codec_decoder.onnx
"""
import os, sys
import numpy as np
import onnx
from onnx import numpy_helper

TABLES = ("w.rest", "rest")


def patch(path):
    m = onnx.load(path)
    done = False
    # stale inferred shapes ([2048, 256] slices of the table) make ORT warn on every load: drop them
    stale = [v for v in m.graph.value_info if any(d.dim_value == 2048 for d in v.type.tensor_type.shape.dim)]
    for v in stale:
        m.graph.value_info.remove(v)
    for init in m.graph.initializer:
        if init.name in TABLES:
            w = numpy_helper.to_array(init)
            if w.shape[1] == 2049:
                print(f"{path}: {init.name} {w.shape} already patched, {len(stale)} stale shapes removed")
                done = True
                break
            assert w.shape[1] == 2048, w.shape
            w = np.concatenate([w, np.zeros_like(w[:, :1])], 1)
            init.CopyFrom(numpy_helper.from_array(w, init.name))
            print(f"{path}: {init.name} -> {w.shape}")
            done = True
    assert done, f"{path}: no residual table ({TABLES})"
    tmp = path + ".tmp"
    onnx.save_model(m, tmp)                    # tables stay inside the file, as before (all < 2 GB)
    os.replace(tmp, path)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        patch(p)
