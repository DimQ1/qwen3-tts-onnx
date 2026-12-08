"""Was the first stressed vowel said as [e] or [o]? (Russian е / ё: "съешь" vs "съёшь")

Finds the first voiced stretch of each WAV (energy + autocorrelation voicing), takes its second half (the vowel
nucleus after the [j] glide) and estimates the second formant with LPC. Checked by ear on ryan: [e] 1450-1600 Hz,
[o] 850-1420 Hz; threshold 1450 (22 of 24 labelled files right). Prints F2 per file and the verdict.

    python tools/eval/vowel_f2.py results/phrase/base results/phrase/accent
"""
import glob, os, sys, wave
import numpy as np
from scipy.signal import resample_poly, lfilter

SR = 10000


def read(p):
    w = wave.open(p)
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64) / 32768
    return resample_poly(x, SR, w.getframerate()) if w.getframerate() != SR else x


def voiced(x, hop=0.01, win=0.03):
    h, n = int(hop * SR), int(win * SR)
    e, v = [], []
    for i in range(0, len(x) - n, h):
        f = x[i:i + n] - x[i:i + n].mean()
        e.append(10 * np.log10((f * f).mean() + 1e-12))
        ac = np.correlate(f, f, "full")[n - 1:]
        lo, hi = SR // 400, SR // 60
        v.append(ac[lo:hi].max() / (ac[0] + 1e-12) if ac[0] > 0 else 0)
    e, v = np.array(e), np.array(v)
    return (e > e.max() - 30) & (v > 0.5), h


def lpc_formants(f, order=12):
    f = lfilter([1, -0.97], 1, f) * np.hamming(len(f))
    r = np.correlate(f, f, "full")[len(f) - 1:len(f) + order]
    a = np.linalg.solve(np.array([[r[abs(i - j)] for j in range(order)] for i in range(order)]) + 1e-9 * np.eye(order), r[1:order + 1])
    roots = np.roots(np.concatenate([[1], -a]))
    roots = roots[np.imag(roots) > 0]
    fr = np.angle(roots) * SR / (2 * np.pi)
    bw = -np.log(np.abs(roots)) * SR / np.pi
    return np.sort(fr[(fr > 200) & (bw < 400)])


def first_vowel_f2(p, min_run=10):
    """Median F2 over the open-vowel frames (F1 350..900 Hz, i.e. after the [j] glide) of the first voiced run longer
    than min_run frames (10 ms each)."""
    x = read(p)
    vo, h = voiced(x)
    k = 0
    while k < len(vo):
        if not vo[k]:
            k += 1; continue
        end = k
        while end + 1 < len(vo) and vo[end + 1]:
            end += 1
        if end - k + 1 >= min_run:
            f2s = []
            for j in range(k, end + 1):
                fm = lpc_formants(x[j * h: j * h + int(0.03 * SR)])
                if len(fm) >= 2 and 350 <= fm[0] <= 900:
                    f2s.append(fm[1])
                    if len(f2s) == 8:
                        break
            return float(np.median(f2s)) if f2s else float("nan")
        k = end + 1
    return float("nan")

if __name__ == "__main__":
    thr = 1450
    for d in sys.argv[1:]:
        res = [(os.path.basename(p), first_vowel_f2(p)) for p in sorted(glob.glob(os.path.join(d, "*.wav")))]
        e = sum(1 for _, f in res if f >= thr)
        print(f"{d}: е {e} / ё {len(res) - e}  |  " + "  ".join(f"{n[:-4]} {f:.0f}{'е' if f >= thr else 'ё'}" for n, f in res))
