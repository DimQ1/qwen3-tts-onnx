"""What does the codec lose when the last residual codebooks are left out?

The decoder sums the embeddings of codebooks 1..15 (RVQ residuals), so leaving codebook k out = adding zero.
A zero row is appended to every 'rest' table (index 2048), and dropped codebooks get that index. Decodes the
reference codes of the calibration phrases (PyTorch reference sampling) with all 16 codebooks and with only the
first K, and reports the log-mel distance to the full decode (dB, 80 mel bands) and the waveform SNR.

    python tools/export/drop_cb.py --ref results/calib/cal_en2.json results/calib/cal_ru2.json --keep 8 10 12 14 --out results/dropcb
"""
import argparse, json, os, wave
import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort


def mel_fb(sr=24000, n_fft=1024, n_mels=80):
    hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    pts = hz(np.linspace(mel(0), mel(sr / 2), n_mels + 2))
    bins = np.floor((n_fft + 1) * pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(n_mels):
        a, b, c = bins[i], bins[i + 1], bins[i + 2]
        fb[i, a:b] = (np.arange(a, b) - a) / max(b - a, 1)
        fb[i, b:c] = (c - np.arange(b, c)) / max(c - b, 1)
    return fb


def logmel(x, fb, n_fft=1024, hop=256):
    w = np.hanning(n_fft)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, n_fft // 2), n_fft)[::hop] * w
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    return 10 * np.log10(spec @ fb.T + 1e-10)


def save(path, x, sr=24000):
    with wave.open(path, "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(sr)
        f.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codec", default="models/codec-12hz/codec_decoder.onnx")
    ap.add_argument("--ref", nargs="+", required=True)
    ap.add_argument("--keep", nargs="+", type=int, default=[8, 10, 12, 14])
    ap.add_argument("--out", default="results/dropcb")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = onnx.load(a.codec)
    for init in m.graph.initializer:
        if init.name == "rest":
            w = numpy_helper.to_array(init)
            print("rest table", w.shape)
            w = np.concatenate([w, np.zeros_like(w[:, :1])], 1)
            init.CopyFrom(numpy_helper.from_array(w, "rest"))
    tmp = os.path.join(a.out, "codec_zero.onnx")
    onnx.save_model(m, tmp, save_as_external_data=True, location="codec_zero.onnx.data")
    s = ort.InferenceSession(tmp, providers=["CPUExecutionProvider"])
    fb = mel_fb()
    res = {k: [] for k in a.keep}
    for refp in a.ref:
        ref = json.load(open(refp, encoding="utf-8"))
        codes = np.array(ref["codes"], np.int64).T[None]  # [1, 16, T]
        full = s.run(None, {"codes": codes})[0][0]
        name = os.path.splitext(os.path.basename(refp))[0]
        save(os.path.join(a.out, f"{name}_k16.wav"), full)
        mf = logmel(full, fb)
        for k in a.keep:
            c = codes.copy(); c[:, k:] = 2048
            y = s.run(None, {"codes": c})[0][0]
            save(os.path.join(a.out, f"{name}_k{k}.wav"), y)
            d = np.sqrt(((logmel(y, fb) - mf) ** 2).mean(1)).mean()
            snr = 10 * np.log10((full ** 2).sum() / (((full - y) ** 2).sum() + 1e-12))
            res[k].append((d, snr))
    for k, v in res.items():
        v = np.array(v)
        print(f"keep {k:2d} codebooks: log-mel distance {v[:, 0].mean():.2f} dB, SNR {v[:, 1].mean():.1f} dB")


if __name__ == "__main__":
    main()
