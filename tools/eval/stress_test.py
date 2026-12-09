"""Which stress marking does Qwen3-TTS follow? Speaks two-syllable homographs whose vowels are split by a voiceless
consonant, in four markings (plain, upper-case vowel, U+0301 after the vowel, '+' before it), and measures the two
voiced runs: the stressed Russian vowel is longer and louder, so log2(dur2/dur1) rises when stress moves to syllable 2.
  python tools/eval/stress_test.py --speaker serena --seeds 3 --out results/stress
"""
import argparse, os, subprocess, json
import numpy as np, librosa

WORDS = {  # word: index of the first and second vowel
    "писать": (1, 4), "хлопок": (2, 4), "атлас": (0, 3), "мука": (1, 3), "плачу": (2, 4), "потом": (1, 3),
}
ACUTE = "́"

def mark(word, pos, how):
    if how == "plain": return word
    i = pos
    if how == "upper": return word[:i] + word[i].upper() + word[i + 1:]
    if how == "acute": return word[:i + 1] + ACUTE + word[i + 1:]
    if how == "plus": return word[:i] + "+" + word[i:]
    raise ValueError(how)

def runs(path):
    y, sr = librosa.load(path, sr=16000)
    hop = 160
    f0, v, _ = librosa.pyin(y, fmin=70, fmax=450, sr=sr, frame_length=1024, hop_length=hop)
    db = 20 * np.log10(librosa.feature.rms(y=y, frame_length=400, hop_length=hop)[0] + 1e-9)[:len(v)]
    v = v & (db > np.max(db) - 30)
    out, i, n = [], 0, len(v)
    while i < n:
        if not v[i]: i += 1; continue
        j = i
        while j < n and (v[j] or (j + 2 < n and v[j + 1] and v[j + 2])): j += 1   # bridge 1-frame holes
        if j - i >= 4: out.append((i, j, float(np.mean(db[i:j])), float(np.nanmax(f0[i:j]))))
        i = j
    return out

ap = argparse.ArgumentParser()
ap.add_argument("--speaker", default="serena")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--out", default="results/stress")
ap.add_argument("--exe", default=r"src\Qwen3Tts.Cli\bin\Release\net11.0\win-x64\qwen3tts.exe")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
rows = []
for word, vows in WORDS.items():
    inputs = [("plain", 0, word)] + [(how, k + 1, mark(word, vows[k], how)) for how in ("upper", "acute", "plus") for k in (0, 1)]
    for how, target, text in inputs:
        for s in range(args.seeds):
            wav = os.path.join(args.out, f"{word}_{how}{target}_s{s}.wav")
            if not os.path.exists(wav):
                subprocess.run([args.exe, "say", text[0].upper() + text[1:] + ".", "--lang", "russian", "--speaker", args.speaker,
                                "--seed", str(s), "--out", wav], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            r = runs(wav)
            if len(r) < 2: rows.append(dict(word=word, how=how, target=target, seed=s, ok=False)); continue
            (a1, b1, e1, p1), (a2, b2, e2, p2) = r[-2], r[-1]
            rows.append(dict(word=word, how=how, target=target, seed=s, ok=True, nruns=len(r),
                             d=float(np.log2((b2 - a2) / (b1 - a1))), e=e2 - e1, f=12 * np.log2(p2 / p1)))
json.dump(rows, open(os.path.join(args.out, f"stress_{args.speaker}.json"), "w"), indent=1)

print(f"log2(dur2/dur1), mean over seeds (higher = stress on syllable 2); speaker {args.speaker}")
print(f"{'word':8} {'plain':>6} | " + " | ".join(f"{h:>5}1 {h:>5}2  gap" for h in ("upper", "acute", "plus")))
for word in WORDS:
    m = lambda how, t: np.mean([x["d"] for x in rows if x["word"] == word and x["how"] == how and x["target"] == t and x["ok"]] or [np.nan])
    cells = [f"{m(h, 1):6.2f} {m(h, 2):6.2f} {m(h, 2) - m(h, 1):4.2f}" for h in ("upper", "acute", "plus")]
    print(f"{word:8} {m('plain', 0):6.2f} | " + " | ".join(cells))
