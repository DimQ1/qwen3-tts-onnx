---
license: apache-2.0
base_model:
  - Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice
  - Qwen/Qwen3-TTS-Tokenizer-12Hz
pipeline_tag: text-to-speech
library_name: onnxruntime
tags:
  - onnx
  - text-to-speech
  - streaming
  - qwen3-tts
language:
  - en
  - ru
  - zh
---

# Qwen3-TTS-12Hz-0.6B-CustomVoice — ONNX / native builds

Converted and quantized builds of
[Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice) and its
12 Hz codec decoder, for the streaming .NET engine
[DimQ1/qwen3-tts-onnx](https://github.com/DimQ1/qwen3-tts-onnx) (ONNX Runtime 1.32: CPU, CUDA, WebGPU).

The repository mirrors the engine's `models` folder:

```powershell
hf download DimQ1/Qwen3-TTS-0.6B-CV-ONNX --local-dir models
```

| Folder | Backend | What |
|---|---|---|
| `qwen3-tts-0.6b-cv/q6` | CPU (native AVX2 engine) | talker int8 (block 16), code predictor GPTQ 6-bit (act-order, layer-2 `down_proj` 8-bit), int8 activations |
| `qwen3-tts-0.6b-cv/int8-fp16` | CUDA | MatMulNBits int8, fp16 compute; `talker_explicit.onnx` and `cp_frame_explicit.onnx` run attention without GroupQueryAttention and are captured as CUDA graphs |
| `qwen3-tts-0.6b-cv/int8` | WebGPU | MatMulNBits int8, fp32 compute; `cp_frame_static.onnx` for WebGPU graph capture |
| `qwen3-tts-0.6b-cv/voices.json` | all | mixed voices made from the built-in speakers (`warm_female`, `deep_male`, `ryan_plus` and others); see the engine README, section Voices |
| `qwen3-tts-0.6b-cv/lexicon.json` | all | pronunciation fixes: whole-word replacements applied before tokenization (for example `съешь` → `съЕшь`, read with е, not ё); see the engine README, section Pronunciation fixes |
| `codec-12hz` | all | streaming codec decoder (`codec_pre`, stateful `codec_post_stream`, fused-Snake and Winograd variants); `codec_pre` and `codec_decoder` carry an extra zero row (code 2048) for the optional `--codebooks` mode |

Each precision folder also holds the embedding tables (`*.f16.bin`), the tokenizer files and
`qwen3_tts_onnx.json` (runtime config).

## Quality and speed

Parakeet ASR gate (6 sentences EN/RU × 2 seeds, reference = fp32: CER 1.35 %, WER 2.65 %), GTX 1660 Ti /
i7-10750H:

| Config | Stream RTF | First audio | CER | WER |
|---|---|---|---|---|
| CUDA int8-fp16 | 0.28 | 122–134 ms | 0.48 % | 0.76 % |
| WebGPU int8 | 0.64 | 297 ms | 0.00 % | 0.00 % |
| CPU q6 | 1.21 | 483 ms | 0.63 % | 1.52 % |

## License

Apache License 2.0, as the original Qwen3-TTS models. The weights are derived from the Qwen team's release;
see the original model cards for details and intended use.
