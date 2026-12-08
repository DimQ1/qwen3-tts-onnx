"""Quality gate for speed work: generate, recognise with Parakeet Ultra, compare with the fp32 reference.

    python tools/eval/gate.py --make-ref                       # once: fp32 reference (WebGPU fp32 = CPU fp32 bit-exact)
    python tools/eval/gate.py --name it1 --matrix "cpu:int8;cuda:int8-fp16;webgpu:fp32" [--args "--no-frame-graph"]

Each config speaks 6 sentences (3 EN + 3 RU, one question each) x 2 seeds through the streaming path
(qwen3tts asr-set --quick). Pass criteria against the reference (sampling noise allowed for):
  * CER at most ref + 2.0 points (character error rate, normalized text);
  * F0 spread (std of log-pitch, semitones) within -12 % .. +15 % of the reference: flattened or wild intonation;
  * no runaway generation (end of speech missed).
Writes results/gate/<name>/gate.md and prints it. A 3-config run takes about 4 minutes on the dev laptop.
"""
import argparse
import shlex
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from asr_score import score  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "src/Qwen3Tts.Cli/bin/Release/net11.0/win-x64/qwen3tts.exe"
WEREVAL = ROOT / "ref/nemotron-speech-csharp/tools/WerEval/bin/Release/net11.0/WerEval.exe"
PARAKEET = Path(os.environ.get("PARAKEET_DIR", r"E:\Learning\Programs\models\parakeet-ultra-onnx\int4"))
GATE = ROOT / "results/gate"
CER_MARGIN, F0_LO, F0_HI = 2.0, -12.0, 15.0


def run(cmd):
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        sys.exit(f"failed ({p.returncode}): {' '.join(map(str, cmd))}\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")
    return p.stdout, time.time() - t


def generate(out, matrix, seeds, extra, exe):
    cmd = [str(exe), "asr-set", "--quick", "--matrix", matrix, "--seeds", str(seeds), "--out", str(out)] + extra
    so, dt = run(cmd)
    print("".join(l + "\n" for l in so.splitlines() if l.startswith(("==", "   "))), end="")
    so, dt2 = run([str(WEREVAL), "parakeet", str(PARAKEET), str(out), "--hyp-out", str(out / "hyp.tsv")])
    return dt, dt2


def speeds(out):
    res = {}
    p = out / "speed.tsv"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            tag, rtf, first, talker, pred, runaway = line.split("\t")
            res[tag] = dict(rtf=float(rtf), first=float(first), talker=float(talker), pred=float(pred), runaway=int(runaway))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--matrix", default="cpu:int8;cuda:int8-fp16;webgpu:fp32")
    ap.add_argument("--args", default="", help="extra qwen3tts arguments, e.g. --no-frame-graph or --tag -x")
    ap.add_argument("--exe", default=str(EXE))
    ap.add_argument("--make-ref", action="store_true")
    a = ap.parse_args()
    extra = shlex.split(a.args) if a.args else []

    ref_dir = GATE / "ref"
    if a.make_ref:
        ref_dir.mkdir(parents=True, exist_ok=True)
        for f in ("hyp.tsv", "speed.tsv"):
            (ref_dir / f).unlink(missing_ok=True)
        generate(ref_dir, "webgpu:fp32", 4, extra, a.exe)
        m = score(ref_dir)
        (ref_dir / "ref.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
        print(json.dumps(m, indent=1))
        return
    ref = next(iter(json.loads((ref_dir / "ref.json").read_text(encoding="utf-8")).values()))

    out = GATE / (a.name or time.strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    for f in ("hyp.tsv", "speed.tsv"):
        (out / f).unlink(missing_ok=True)
    t0 = time.time()
    tg, ta = generate(out, a.matrix, 2, extra, a.exe)
    m = score(out)
    sp = speeds(out)
    lines = [f"# Gate {out.name}: {a.matrix} {a.args}".rstrip(), "",
             f"Reference (fp32, 24 utterances): CER {ref['cer']:.2f} %, WER {ref['wer']:.2f} %, F0 spread {ref['f0']:.2f} st", "",
             "| Config | stream RTF | first audio | talker ms/f | predictor ms/f | CER | dCER | WER | F0 spread | dF0 | runaway | verdict |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    ok_all = True
    for cfg, r in sorted(m.items()):
        s = sp.get(cfg, {})
        dcer = r["cer"] - ref["cer"]
        df0 = 100 * (r["f0"] / ref["f0"] - 1)
        fails = []
        if dcer > CER_MARGIN: fails.append("CER")
        if not F0_LO <= df0 <= F0_HI: fails.append("F0")
        if s.get("runaway", 0): fails.append("runaway")
        ok_all &= not fails
        lines.append(f"| {cfg} | {s.get('rtf', float('nan')):.3f} | {s.get('first', 0):.0f} ms | {s.get('talker', 0):.1f} | {s.get('pred', 0):.1f} | "
                     f"{r['cer']:.2f} % | {dcer:+.2f} | {r['wer']:.2f} % | {r['f0']:.2f} | {df0:+.1f} % | {s.get('runaway', 0)} | "
                     f"{'PASS' if not fails else 'FAIL: ' + ', '.join(fails)} |")
    lines += ["", f"Time: generation {tg:.0f} s, ASR {ta:.0f} s, total {time.time() - t0:.0f} s"]
    text = "\n".join(lines)
    (out / "gate.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
