"""Winograd minimal filtering F(m, r) for 1-D convolutions (ONNX Conv is a correlation), built from ONNX ops.

y_j = sum_k g_k d_{j+k} for m outputs from n = m + r - 1 inputs costs n multiplies instead of m * r:
    y = A^T [(G g) * (B^T d)]
Toom-Cook on points p (n - 1 finite points and infinity): with the Vandermonde evaluations D (n x m) and E (n x r),
and V (n x n), the linear convolution is c = V^-1 diag(E h) D u, so its transpose, the correlation, is
    y = D^T diag(E g) V^-T d,  i.e.  A = D,  G = E,  B^T = V^-T.

`wino_conv` returns the nodes and initializers that replace Conv(x, W[Co, Ci, r], dilation 1, no padding):
  1. input transform: depthwise Conv, kernel n, stride m  ->  [1, Ci * n, tiles]
  2. Reshape/Transpose to [1, n * Ci, tiles] (transform point major)
  3. grouped 1x1 Conv, group n, weights G W per point  ->  [1, n * Co, tiles]
  4. output transform: MatMul with A^T over the point axis, Transpose/Reshape back to [1, Co, tiles * m].
Run as a script it benchmarks the decomposition against plain Conv on ORT CPU.
"""
from fractions import Fraction
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

POINTS = [0, 1, -1, 2, -2, Fraction(1, 2), Fraction(-1, 2), 3, -3, Fraction(1, 3), Fraction(-1, 3), 4, -4]


def matrices(m, r):
    n = m + r - 1
    p = POINTS[: n - 1]

    def vander(cols):
        rows = [[Fraction(x) ** j for j in range(cols)] for x in p]
        rows.append([Fraction(0)] * (cols - 1) + [Fraction(1)])      # infinity: the leading coefficient
        return rows

    D, E, V = vander(m), vander(r), vander(n)
    # exact inverse of V (Gauss-Jordan over the rationals)
    M = [row[:] + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(V)]
    for c in range(n):
        piv = next(i for i in range(c, n) if M[i][c] != 0)
        M[c], M[piv] = M[piv], M[c]
        inv = 1 / M[c][c]
        M[c] = [v * inv for v in M[c]]
        for i in range(n):
            if i != c and M[i][c] != 0:
                f = M[i][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[c])]
    Vinv = [row[n:] for row in M]
    f64 = lambda X: np.array([[float(v) for v in row] for row in X])
    A, G, BT = f64(D), f64(E), f64(Vinv).T
    return A, G, BT                                   # A [n, m], G [n, r], BT [n, n]


def wino_conv(name, x, w, m, out):
    """Nodes for y = Conv(x, w) (dilation 1, no pads, x [N, Ci, tiles * m + r - 1]) -> [N, Co, tiles * m].
    w [Co, Ci, r] float32."""
    co, ci, r = w.shape
    n = m + r - 1
    A, G, BT = matrices(m, r)
    c = lambda v, s: numpy_helper.from_array(np.array(v, np.int64), f"{name}/{s}")
    inits = [
        numpy_helper.from_array(np.tile(BT[:, None, :], (ci, 1, 1)).astype(np.float32), f"{name}/bt"),       # [ci*n, 1, n]
        numpy_helper.from_array(np.einsum("nr,oir->noi", G, w.astype(np.float64)).reshape(n * co, ci, 1).astype(np.float32), f"{name}/u"),
        numpy_helper.from_array(A.T.astype(np.float32), f"{name}/at"),                                         # [m, n]
        c([0, ci, n, -1], "s1"), c([0, n * ci, -1], "s2"), c([0, n, -1], "s3"), c([0, m, co, -1], "s4"), c([0, co, -1], "s5"),
    ]
    nodes = [
        helper.make_node("Conv", [x, f"{name}/bt"], [f"{name}/v"], group=ci, strides=[m], kernel_shape=[n]),
        helper.make_node("Reshape", [f"{name}/v", f"{name}/s1"], [f"{name}/v1"]),
        helper.make_node("Transpose", [f"{name}/v1"], [f"{name}/v2"], perm=[0, 2, 1, 3]),        # point major
        helper.make_node("Reshape", [f"{name}/v2", f"{name}/s2"], [f"{name}/v3"]),
        helper.make_node("Conv", [f"{name}/v3", f"{name}/u"], [f"{name}/mm"], group=n, kernel_shape=[1]),
        helper.make_node("Reshape", [f"{name}/mm", f"{name}/s3"], [f"{name}/m1"]),
        helper.make_node("MatMul", [f"{name}/at", f"{name}/m1"], [f"{name}/y1"]),                 # [N, m, co*tiles]
        helper.make_node("Reshape", [f"{name}/y1", f"{name}/s4"], [f"{name}/y2"]),
        helper.make_node("Transpose", [f"{name}/y2"], [f"{name}/y3"], perm=[0, 2, 3, 1]),        # [N, co, tiles, m]
        helper.make_node("Reshape", [f"{name}/y3", f"{name}/s5"], [out]),
    ]
    return nodes, inits


def wino_conv_any(name, x, w, b, d, m, out):
    """Replacement for Conv(x, w, b, dilations=[d], no pads) for any input length L = T + (r - 1) d:
    zero-pad the end so each of the d phases holds Q = ceil(T / (d m)) m outputs, split the phases into the batch
    (x[c, q d + p] -> [p, c, q]: a dilated correlation is d plain ones), run F(m, r), interleave back, keep T."""
    co, ci, r = w.shape
    c = lambda v, s: numpy_helper.from_array(np.array(v, np.int64), f"{name}/{s}")
    inits = [c([2], "ax"), c([0], "zero"), c([(r - 1) * d], "ctx"), c([d * m], "dm"), c([m], "m"), c([d], "d"),
             c([r - 1], "r1"), c([1], "one"), c([0, 0, 0, 0, 0], "p5")] + ([c([ci, -1, d], "ph"), c([1, co, -1], "un")] if d > 1 else [])
    if b is not None:
        inits.append(numpy_helper.from_array(b.reshape(1, co, 1).astype(np.float32), f"{name}/bias"))
    P = f"{name}/"
    nodes = [
        helper.make_node("Shape", [x], [P + "shape"]),
        helper.make_node("Gather", [P + "shape", P + "ax"], [P + "L"], axis=0),
        helper.make_node("Sub", [P + "L", P + "ctx"], [P + "T"]),
        helper.make_node("Add", [P + "T", P + "dm"], [P + "t1"]),
        helper.make_node("Sub", [P + "t1", P + "one"], [P + "t2"]),        # ceil(T / dm) = (T + dm - 1) // dm
        helper.make_node("Div", [P + "t2", P + "dm"], [P + "t3"]),
        helper.make_node("Mul", [P + "t3", P + "m"], [P + "Q"]),
        helper.make_node("Add", [P + "Q", P + "r1"], [P + "Qr"]),
        helper.make_node("Mul", [P + "Qr", P + "d"], [P + "Lp"]),
        helper.make_node("Sub", [P + "Lp", P + "L"], [P + "pad"]),
        helper.make_node("Concat", [P + "p5", P + "pad"], [P + "pads"], axis=0),
        helper.make_node("Pad", [x, P + "pads"], [P + "xp"]),
    ]
    src = P + "xp"
    if d > 1:
        nodes += [helper.make_node("Reshape", [src, P + "ph"], [P + "x1"]),
                  helper.make_node("Transpose", [P + "x1"], [P + "x2"], perm=[2, 0, 1])]     # [d, ci, Q + r - 1]
        src = P + "x2"
    wn, wi = wino_conv(name + "/w", src, w, m, P + "y")
    nodes += wn; inits += wi
    y = P + "y"
    if d > 1:
        nodes += [helper.make_node("Transpose", [y], [P + "y1"], perm=[1, 2, 0]),               # [co, Q, d]
                  helper.make_node("Reshape", [P + "y1", P + "un"], [P + "y2"])]
        y = P + "y2"
    nodes.append(helper.make_node("Slice", [y, P + "zero", P + "T", P + "ax"], [P + "ys" if b is not None else out]))
    if b is not None:
        nodes.append(helper.make_node("Add", [P + "ys", P + "bias"], [out]))
    return nodes, inits


def _bench():
    """Padded/polyphase replacement against Conv(dilation d) with bias, at the vocoder's chunk sizes and odd T."""
    import time
    import onnxruntime as ort
    rng = np.random.default_rng(0)
    so = ort.SessionOptions(); so.intra_op_num_threads = 2
    for C, T, m in ((768, 256, 4), (384, 1280, 4), (192, 5120, 4), (96, 15360, 6), (384, 1001, 4)):
        for d in (1, 3, 9):
            w = (rng.standard_normal((C, C, 7)) / np.sqrt(7 * C)).astype(np.float32)
            b = rng.standard_normal(C).astype(np.float32)
            x = rng.standard_normal((1, C, T + 6 * d)).astype(np.float32)
            res = {}
            for label in ("conv", "wino"):
                X = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, C, None])
                Y = helper.make_tensor_value_info("y", TensorProto.FLOAT, None)
                if label == "conv":
                    nodes = [helper.make_node("Conv", ["x", "w", "b"], ["y"], kernel_shape=[7], dilations=[d])]
                    inits = [numpy_helper.from_array(w, "w"), numpy_helper.from_array(b, "b")]
                else:
                    nodes, inits = wino_conv_any("c", "x", w, b, d, m, "y")
                g = helper.make_graph(nodes, "g", [X], [Y], inits)
                mdl = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
                s = ort.InferenceSession(mdl.SerializeToString(), so, providers=["CPUExecutionProvider"])
                y = s.run(None, {"x": x})[0]
                for _ in range(3): s.run(None, {"x": x})
                t0 = time.perf_counter(); k = 20
                for _ in range(k): s.run(None, {"x": x})
                res[label] = ((time.perf_counter() - t0) / k * 1e3, y)
            (tc, ref), (tw, y) = res["conv"], res["wino"]
            assert y.shape == ref.shape, (y.shape, ref.shape)
            snr = 10 * np.log10((ref ** 2).sum() / ((y - ref) ** 2).sum())
            print(f"C={C} T={T} d={d} F({m},7): conv {tc:.3f} ms, winograd {tw:.3f} ms (x{tc / tw:.2f}), SNR {snr:.0f} dB", flush=True)


if __name__ == "__main__":
    _bench()