"""PyTorch reference run of Qwen3-TTS (greedy) to produce golden codec codes for the ONNX/C# parity check."""
import argparse, json, os, time, sys
import numpy as np
import torch
import soundfile as sf

from qwen_tts import Qwen3TTSModel

CASES = {
    "en": ("english", "Hello! This is a streaming speech synthesis test running on ONNX Runtime."),
    "ru": ("russian", "Привет! Это тест потокового синтеза речи на ONNX Runtime."),
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--speaker", default="ryan")
    ap.add_argument("--max-new-tokens", type=int, default=600)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    tts = Qwen3TTSModel.from_pretrained(args.model, device_map="cpu", dtype=torch.float32, attn_implementation="eager")
    model = tts.model
    for key, (lang, text) in CASES.items():
        for streaming_text in (False, True):
            ids = tts._tokenize_texts([tts._build_assistant_text(text)])
            t0 = time.time()
            with torch.no_grad():
                codes_list, _ = model.generate(
                    input_ids=ids, languages=[lang], speakers=[args.speaker],
                    non_streaming_mode=not streaming_text, max_new_tokens=args.max_new_tokens,
                    do_sample=False, subtalker_dosample=False, repetition_penalty=1.05)
            gen_s = time.time() - t0
            codes = codes_list[0]  # [T,16]
            with torch.no_grad():
                wav, sr = model.speech_tokenizer.decode([{"audio_codes": codes}])
            wav = wav[0]
            tag = f"{key}_{'stream' if streaming_text else 'full'}"
            sf.write(os.path.join(args.out, f"ref_{tag}.wav"), wav, sr)
            with open(os.path.join(args.out, f"ref_{tag}.json"), "w", encoding="utf-8") as f:
                json.dump({"text": text, "language": lang, "speaker": args.speaker, "streaming_text": streaming_text,
                           "input_ids": ids[0][0].tolist(), "codes": codes.tolist(),
                           "gen_seconds": gen_s, "audio_seconds": len(wav) / sr}, f, ensure_ascii=False)
            print(f"{tag}: frames={codes.shape[0]} audio={len(wav)/sr:.2f}s gen={gen_s:.1f}s", flush=True)

if __name__ == "__main__":
    main()
