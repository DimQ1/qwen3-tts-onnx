"""Speaks a text with the original PyTorch Qwen3-TTS (qwen-tts package, default sampling) for comparison with the ONNX engine.
  python tools/eval/ref_say.py --text-file results/business/text.txt --speaker serena --out results/business/ref_serena.wav
Lines of the text file are joined into one paragraph (one pass, like `qwen3tts say`)."""
import argparse, time
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="hf/Qwen3-TTS-12Hz-0.6B-CustomVoice")
ap.add_argument("--text-file", required=True)
ap.add_argument("--speaker", nargs="+", required=True)
ap.add_argument("--language", default="russian")
ap.add_argument("--out", required=True, help="output WAV; with several speakers, {speaker} in the name is replaced")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=0)
args = ap.parse_args()
if args.threads: torch.set_num_threads(args.threads)
text = " ".join(l.strip() for l in open(args.text_file, encoding="utf-8") if l.strip())
tts = Qwen3TTSModel.from_pretrained(args.model, device_map="cpu", dtype=torch.float32, attn_implementation="sdpa")
for sp in args.speaker:
    torch.manual_seed(args.seed)
    t0 = time.time()
    with torch.no_grad():
        wavs, sr = tts.generate_custom_voice(text=text, speaker=sp, language=args.language)
    out = args.out.replace("{speaker}", sp)
    sf.write(out, wavs[0], sr)
    print(f"{sp}: {len(wavs[0]) / sr:.1f}s audio in {time.time() - t0:.0f}s -> {out}", flush=True)
