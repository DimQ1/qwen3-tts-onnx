"""Scores an `qwen3tts asr-set` folder after WerEval (Parakeet Ultra) wrote its hypotheses.

    WerEval.exe parakeet <parakeet-ultra-onnx/int4> <set> --hyp-out <set>/hyp.tsv
    python tools/eval/asr_score.py <set> [--ref cpu-fp32] [--out <set>/asr_report.md]

Per config: normalized WER and CER (lower case, ё→е, no punctuation) for EN, RU and both, plus a prosody proxy:
F0 spread in semitones (std of log-F0 over voiced 10 ms frames, autocorrelation pitch tracker) and the median F0.
Flattened intonation shows up as a smaller F0 spread than the fp32 reference. Sampling makes every run different,
so the set has several seeds per sentence; differences of a few tenths of a percent are noise.
"""
import argparse
import re
import sys
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np


def norm(t: str) -> str:
    t = t.lower().replace("ё", "е")
    t = re.sub(r"[^\w\s]", " ", t)
    return " ".join(t.split())


def lev(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def read_wav(p: Path):
    with wave.open(str(p)) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    return x, sr


def f0_track(x, sr, fmin=60.0, fmax=400.0, hop=0.01, win=0.04):
    """Normalized-autocorrelation pitch per frame; returns voiced F0 values (Hz)."""
    h, n = int(sr * hop), int(sr * win)
    lo, hi = int(sr / fmax), int(sr / fmin)
    rms_all = np.sqrt(np.mean(x ** 2)) + 1e-9
    out = []
    for s in range(0, len(x) - n - hi, h):
        f = x[s:s + n + hi]
        seg = f[:n] - f[:n].mean()
        e0 = np.dot(seg, seg)
        if np.sqrt(e0 / n) < 0.1 * rms_all:
            continue
        g = np.lib.stride_tricks.sliding_window_view(f, n)[lo:hi]
        g = g - g.mean(axis=1, keepdims=True)
        c = (g @ seg) / (np.sqrt(e0 * np.einsum("ij,ij->i", g, g)) + 1e-12)
        m = float(c.max())
        k = int(np.argmax(c >= 0.9 * m))        # first lag close to the best one: avoids octave-down errors
        if m > 0.6:
            out.append(sr / (lo + k))
    return np.array(out)


def score(root, hyp_path=None):
    """Per config: {cfg: {wer_en, wer_ru, cer_en, cer_ru, wer, cer, f0_en, f0_ru, f0, f0_med, files}}."""
    root = Path(root)
    hyps = {}
    for line in Path(hyp_path or root / "hyp.tsv").read_text(encoding="utf-8").splitlines():
        if "\t" in line:
            k, v = line.split("\t", 1)
            hyps[k] = v
    agg = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0, 0, []]))  # cfg -> lang -> [werr, wn, cerr, cn, files, f0spreads]
    medians = defaultdict(list)
    for rel, hyp in sorted(hyps.items()):
        cfg, lang = rel.split("/")[0], rel.split("/")[1]
        wav = root / rel
        ref = norm(wav.with_suffix(".txt").read_text(encoding="utf-8"))
        h = norm(hyp)
        s = agg[cfg][lang]
        s[0] += lev(ref.split(), h.split()); s[1] += len(ref.split())
        s[2] += lev(ref.replace(" ", ""), h.replace(" ", "")); s[3] += len(ref.replace(" ", ""))
        s[4] += 1
        x, sr = read_wav(wav)
        f0 = f0_track(x, sr)
        if len(f0) > 10:
            s[5].append(float(np.std(12 * np.log2(f0))))
            medians[cfg].append(float(np.median(f0)))
    out = {}
    for cfg in sorted(agg):
        r = {"cfg": cfg}
        tw = tn = tc = tcn = 0
        spreads = []
        for lang in ("en", "ru"):
            s = agg[cfg].get(lang)
            if not s:
                continue
            r[f"wer_{lang}"] = 100 * s[0] / max(1, s[1]); r[f"cer_{lang}"] = 100 * s[2] / max(1, s[3])
            r[f"f0_{lang}"] = float(np.mean(s[5])) if s[5] else float("nan")
            tw += s[0]; tn += s[1]; tc += s[2]; tcn += s[3]; spreads += s[5]
        r["wer"] = 100 * tw / max(1, tn); r["cer"] = 100 * tc / max(1, tcn)
        r["f0"] = float(np.mean(spreads)) if spreads else float("nan")
        r["f0_med"] = float(np.median(medians[cfg])) if medians[cfg] else float("nan")
        r["files"] = sum(agg[cfg][l][4] for l in agg[cfg])
        out[cfg] = r

    return out


def table(rows, ref=None):
    lines = [
        "| Config | Files | WER EN | WER RU | WER | CER | F0 spread EN, st | F0 spread RU, st | F0 spread vs ref | median F0, Hz |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        rel = f"{100 * (r['f0'] / ref['f0'] - 1):+.1f}%" if ref and r is not ref else "ref"
        lines.append(f"| {r['cfg']} | {r['files']} | {r.get('wer_en', 0):.2f}% | {r.get('wer_ru', 0):.2f}% | {r['wer']:.2f}% | "
                     f"{r['cer']:.2f}% | {r.get('f0_en', 0):.2f} | {r.get('f0_ru', 0):.2f} | {rel} | {r['f0_med']:.0f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--hyp", default=None)
    ap.add_argument("--ref", default="cpu-fp32")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = score(a.set, a.hyp)
    rows = sorted(res.values(), key=lambda r: (r["cfg"] != a.ref, r["cfg"]))
    text = table(rows, res.get(a.ref))
    print(text)
    out = Path(a.out) if a.out else Path(a.set) / "asr_report.md"
    out.write_text("# ASR (Parakeet Ultra int4) and prosody check\n\n" + text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
