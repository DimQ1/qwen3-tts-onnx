# Qwen3-TTS 12Hz on ONNX Runtime (.NET 11)

A streaming test application for Qwen3-TTS-12Hz-0.6B-CustomVoice. It uses hand-built, optimized ONNX graphs on
ONNX Runtime 1.32 and has no third-party packages: only `Microsoft.ML.OnnxRuntime.Gpu.Windows` and
`Microsoft.ML.OnnxRuntime.EP.WebGpu`. It runs on CPU, CUDA and WebGPU, and the backend can be switched at
runtime.

## Layout

| Path | What |
|---|---|
| `tools/export/build_lm_onnx.py` | builds `talker.onnx` and `code_predictor.onnx` directly from the safetensors (opset 24, GroupQueryAttention with a shared past/present KV buffer, fused QKV and gate-up, RMSNormalization / SkipSimplifiedLayerNormalization) plus the embedding tables |
| `tools/export/quantize_lm.py` | MatMulNBits int8/int4 (block size, accuracy level, `--exclude`, `--keep-lm-head`); the code-predictor heads stay unquantized |
| `tools/export/calibrate.py` | per-channel absmax of every quantized MatMul input over real prompts (`act_stats.npz`), for SmoothQuant |
| `tools/export/quant_eval.py` | teacher-forced quality check of a quantized model against fp32: KL divergence and top-1 agreement per codebook |
| `tools/export/build_cpu_int8.ps1` | the whole CPU int8 pipeline: calibrate, smoothed fp32 graphs, int8 and int8-fast, evaluation |
| `tools/export/export_codec_stream.py`, `fix_conv_pads.py` | exact streaming codec decoder: `codec_pre` (RVQ + transformer with a 72-frame sliding-window KV cache) and `codec_post` (convolutions and upsampler with an 8-frame context) |
| `tools/export/export_codec_post_stream.py` | stateful vocoder `codec_post_stream`: every causal conv and ConvTranspose carries its own tail as state, so each chunk is decoded once, without recomputing context |
| `tools/export/build_cp_frame.py`, `check_cp_frame.py` | the 15 code-predictor steps plus sampling unrolled into one graph (`cp_frame.onnx`; `--kv static` → `cp_frame_static.onnx` for WebGPU graph capture; `--attn explicit` → `cp_frame_explicit.onnx`, attention without GroupQueryAttention, for CUDA) and its greedy parity check |
| `tools/export/explicit_talker.py` | rewrites `talker.onnx` without GroupQueryAttention (RotaryEmbedding, ScatterND into the cache, split-K attention) → `talker_explicit.onnx`, the CUDA default; the weights stay in `talker.onnx.data` |
| `tools/export/export_native.py` | native CPU weights `talker.q8.bin` / `code_predictor.q8.bin` (Q3N1 v2): int8 weights in 32×32 tiles with fp16 block scales (talker block 16, predictor block 32); `--cp-bits 6` packs the predictor into 6-bit tiles (`q6`); `--layout pairs` orders each tile by row pairs for the int16-activation kernel |
| `tools/export/fakequant_eval.py` | rounds an fp32 ONNX model's weights the same way (`--block`, `--talker-block`, `--heads`): KL experiments and the `native-check` parity reference `models/exp/q8ref` |
| `tools/export/bench_matmul.py` | memory-bandwidth microbenchmark of M = 1 MatMul / MatMulNBits chains per thread count |
| `tools/export/op_bench.py`, `lm_variants.py` | GPU kernel experiments for `qwen3tts bench-graph`: single-op graphs (matmul bandwidth, per-kernel floor) and ablated copies of an LM graph (no attention, no q/k norm) |
| `tools/export/fuse_snake.py` | `codec_post_stream_snake.onnx`: the vocoder's 29 SnakeBeta activations (5 ops each) fused into one custom op, `qwen3tts.Snake` |
| `tools/export/calib_generate.py` | sampled PyTorch generations (runtime sampling settings) as calibration / held-out phrases in `results/calib/` |
| `tools/export/gptq.py` | `collect`: Hessians XᵀX of every projection input (teacher-forced fp32 ONNX); `quant`: GPTQ (`--act-order`, `--bits-map`, `--smooth` SmoothQuant, `--lowrank`, `--act-bits 8` emulation) writing `<graph>.levels.npz` for `export_native.py --levels / --talker-levels` |
| `tools/export/graft.py` | sensitivity probe: a talker whose chosen layers / projections come from another (quantized) talker |
| `tools/export/winograd.py`, `wino_vocoder.py` | Winograd F(m,7) convolutions from ONNX ops and `codec_post_stream_wino.onnx` (opt-in `Q3_WINO=1`) |
| `tools/eval/gate.py`, `asr_score.py` | Parakeet quality gate: streams the quick ASR set, transcribes it, scores CER/WER, F0 spread and runaways against the reference |
| `tools/export/ref_generate.py`, `ort_generate.py` | PyTorch greedy reference and Python ORT parity runner |
| `src/Qwen3Tts.Onnx` | library: tokenizer (byte-level BPE), prompt builder, sampler, `LmRunner` (IOBinding, device-resident KV), streaming decoder, `Qwen3TtsEngine`; `Native/` is the native CPU LM (`NativeLm`, `Q8Matrix` AVX2 kernels, `WorkerPool`); `CustomOps` registers CPU ops written in C# through the ORT C API |
| `src/Qwen3Tts.Cli` | `qwen3tts` CLI: `say`, `chat` (interactive, `:cpu` / `:cuda` / `:webgpu` switch at runtime), `test`, `asr-set`, `compare`, `compare-frame`, `bench`, `bench-frame`, `bench-graph`, `prefix-check`, `bench-decoder`, `decoder-check`, `native-check`, `native-bench`, `native-kernel`, `devices` |
| `models/qwen3-tts-0.6b-cv/<precision>` | q8, q6 (native CPU); fp32, int8, int8-fast, int4 (CPU / WebGPU); fp16, int8-fp16, int4-fp16 (CUDA / WebGPU) |
| `models/codec-12hz` | codec decoder graphs |
| `results/<stamp>` | test reports (`report.md`, `report.json`, `log.txt`, WAVs) |

## Get the models

The converted models are on Hugging Face:
[DimQ1/Qwen3-TTS-0.6B-CV-ONNX](https://huggingface.co/DimQ1/Qwen3-TTS-0.6B-CV-ONNX). The repository mirrors the
`models` folder, so it can be downloaded straight into it:

```powershell
hf download DimQ1/Qwen3-TTS-0.6B-CV-ONNX --local-dir models
```

It holds the default precisions (`q6` for CPU, `int8-fp16` for CUDA, `int8` for WebGPU) and the codec decoder
(`codec-12hz`). The other precisions can be rebuilt with the scripts in `tools/export` from
[Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice).

## Build and run

```powershell
dotnet build Qwen3Tts.slnx -c Release
```

```powershell
src\Qwen3Tts.Cli\bin\Release\net11.0\win-x64\qwen3tts.exe say "Привет! Это тест потокового синтеза." --lang russian --backend cuda --play
```

```powershell
src\Qwen3Tts.Cli\bin\Release\net11.0\win-x64\qwen3tts.exe chat --backend cpu
```

```powershell
src\Qwen3Tts.Cli\bin\Release\net11.0\win-x64\qwen3tts.exe test
```

CUDA needs the CUDA 13 and cuDNN 9 DLLs. The app adds `CUDA_PATH\bin\x64` and the cuDNN folder (from
`CUDNN_PATH` or `Program Files\NVIDIA\CUDNN`) to `PATH` itself.

Default precisions:

| Backend | Default precision |
|---|---|
| CPU | q6 (native engine: int8 talker, GPTQ 6-bit predictor with int8 activations, fp16 KV cache; needs AVX2 + FMA). The vocoder uses the fused Snake op. |
| CUDA | int8-fp16 (talker and code predictor frame without GroupQueryAttention, both captured as CUDA graphs) |
| WebGPU | int8 (smoothed weights, fp32 compute) |

## Voices

The CustomVoice model has 9 built-in speakers: `serena`, `vivian`, `uncle_fu`, `ryan`, `aiden`, `ono_anna`,
`sohee`, `eric` (Sichuan dialect) and `dylan` (Beijing dialect). Pick one with `--speaker` (CLI), `:speaker`
(chat) or `TtsRequest.Speaker` (API). `:speakers` in the chat lists the speakers and the mixed voices.

Each speaker is one row of the codec embedding table, placed in the prompt as a tag. New voices are made by
mixing these rows:

```
v = mean + Σ wᵢ · (speakerᵢ − mean)
```

where `mean` is the average of the 9 speaker rows. With weights that sum to 1 this is a plain weighted blend.
A single speaker with a weight above 1 pushes the voice further from the average, which exaggerates it; weights
far above 1.5 or negative weights leave the range the model was trained on and may break the speech.

There are two ways to use a mix.

**Inline**, anywhere a speaker name is accepted: `name:weight` parts joined with `+`. A name without a weight
counts as 1.

```powershell
src\Qwen3Tts.Cli\bin\Release\net11.0\win-x64\qwen3tts.exe say "Привет!" --lang russian --speaker "serena:0.6+vivian:0.4"
```

**Named**, in `voices.json` next to the model (`models/qwen3-tts-0.6b-cv/voices.json`; another path can be set
with `EngineOptions.VoicesFile`). Comments and trailing commas are allowed:

```jsonc
{
  "warm_female": { "mix": { "serena": 0.5, "vivian": 0.5 }, "description": "Serena and Vivian, half and half" },
  "ryan_plus":   { "mix": { "ryan": 1.3 },                  "description": "Ryan, exaggerated" }
}
```

Then `--speaker warm_female`. The repository's [voices.json](voices.json) has six examples (`warm_female`,
`soft_female`, `deep_male`, `bright_male`, `neutral`, `ryan_plus`); the Hugging Face model folder has the same
file. Edit it or add your own voices; the file is read when the engine starts.

Notes:

- A dialect follows the speaker with the largest weight: a mix led by `eric` or `dylan` speaks the dialect for
  Chinese text.
- The prompt prefix cache on CUDA is keyed by the mix, so each voice is computed once and reused.
- Mixing only moves between the built-in timbres; it does not clone a voice from audio. Cloning needs the
  Base model (Qwen3-TTS-12Hz-0.6B-Base) with its speaker encoder, which this engine does not export yet.

**Calm, flat voices.** How much a voice varies its pitch is mostly a property of the speaker. F0 spread (standard
deviation of log-pitch in semitones over the gate's 24 RU/EN phrases, CPU q6; lower is flatter, noise about ±10 %):

| ono_anna | serena | vivian | sohee | uncle_fu | eric | aiden | ryan (default) | dylan |
|---|---|---|---|---|---|---|---|---|
| 2.58 | 2.82 | 3.27 | 3.62 | 3.79 | 4.00 | 4.04 | 4.86 | 5.16 |

For an even, unemotional read pick `ono_anna` or `serena` (female) or `uncle_fu`, `eric` or `aiden` (male); all read
Russian and English with CER ≤ 1.9 %. What did not help, within that noise: mixing the flat speakers (a mix is not
flatter than its parts), a lower sampling temperature (`--temperature 0.6`), and style instructions.
`TtsRequest.Instruct` / `--instruct "..."` sends an instruction as qwen-tts does for the 1.7B CustomVoice, but the
0.6B model does not follow it (qwen-tts drops it for 0.6B): "speak flat and monotone" and "speak very excitedly" gave
the same pitch spread. It is kept for a future 1.7B build.

Gate check (CPU q6, 24 utterances, Parakeet): `warm_female` CER 0.79 %, F0 spread 2.99 st, between its parts
`serena` (1.75 %, 2.82 st) and `vivian` (1.90 %, 3.27 st); `deep_male` CER 0.79 %, F0 spread 4.15 st. None ran
away. (The gate's F0 check compares with the `ryan` reference, so other voices fail it by design.)

## Pronunciation fixes

Russian texts usually write ё as е, and the model learned that: some words with е are read with ё. "Съешь" in
"Съешь же ещё этих мягких французских булок…" comes out as "съёшь" in 7 of 8 seeds, and in all of them at a lower
temperature (0.7). Spelling it with a soft sign (сьешь) or writing "еще" without ё does not help, and "+" before the
vowel breaks the word. Marking the stressed vowel does. A stress mark (`Съе́шь`, U+0301 after the vowel) is read with е
in all 8 seeds by ear, but makes the word emphatic. An upper-case stressed vowel (`СъЕшь`) is read with е and keeps
the reading even and narrative, so the lexicon uses that form.

`lexicon.json` next to the model (`models/qwen3-tts-0.6b-cv/lexicon.json`, or `EngineOptions.LexiconFile`) replaces
whole words before tokenization, so the text itself needs no marks. Keys are case-insensitive, and a capitalized word
keeps its capital:

```jsonc
{ "съешь": "съЕшь" }
```

The repository's [lexicon.json](lexicon.json) holds this entry; add the words your texts need.

**How to mark stress.** Write the stressed vowel in upper case (`замОк`, `мукА`, `плачУ`); keep the rest of the word
in lower case. Measured on six homographs spoken alone (писать, хлопок, атлас, мука, плачу, потом; 2 readings × 3 seeds,
serena, `tools/eval/stress_test.py`), Parakeet heard the intended word in:

| Marking | Example | Word read correctly | What goes wrong |
|---|---|---|---|
| none | `мука` | 14 of 18 | |
| upper-case vowel | `мукА` | 30 of 36 | an odd slip, like the unmarked word |
| U+0301 after the vowel | `мука́` | 8 of 36 | extra sounds: "Пьюсать", "По ютам", "Хлапойок" |
| `+` before the vowel | `мук+а` | 2 of 36 | read aloud as "плюс": "мук плюс а" |

The tokenizer splits every marked word into pieces and gives the stressed vowel a token of its own, so the model sees
the mark; only the upper-case form keeps the word intact. A stressed vowel at the start of a sentence cannot be
marked this way (the capital is already there). In sentences (`tools/eval/stress_pairs.txt`, both readings of six
homographs in neutral context) all 36 takes are recognised as the intended words, and by ear the stress lands where
the upper-case vowel puts it (ASR does not hear stress, so this part was checked by listening).
`tools/eval/phrase_seeds.ps1` speaks one phrase over several seeds (and runs Parakeet), and
`tools/eval/vowel_f2.py` checks е/ё in the first word by its second formant (agrees with listening on 22 of 24 files).

## Streaming

A generator thread produces one codec frame (80 ms of audio) per step: one talker step, then 15 code-predictor
steps. The decoder thread turns frames into audio chunks as they arrive. The first chunk comes after 2 frames,
then chunks of at least 8 frames, or everything that is ready, up to 24.

The codec decoder is streamed exactly. Its transformer keeps a KV cache. The vocoder (`codec_post_stream.onnx`)
is stateful: each causal convolution keeps its last `(k−1)·d` input samples and each ConvTranspose its last
input frames, all packed into one state vector (134 208 floats) that is passed from chunk to chunk. Compared
with the older 8-frame-context path, this halved the decoder's cost on CPU (0.84 → 0.46 s per second of audio
on 3 threads). The streamed audio equals one-shot decoding to within float rounding (114 dB SNR in the export
check); the test suite checks this on every run. Without `codec_post_stream.onnx` the engine falls back to the
context path.

## Notes on the GPU backends

- **KV cache on the device.** KV tensors are allocated from the session's device allocator, zero-filled, and
  bound as both `past_*` and `present_*`. GroupQueryAttention then appends in place. Uninitialised device memory
  must be cleared, because the attention kernels weight the unused tail of the buffer by 0, and 0 × NaN = NaN.
- **Per-step inputs.** These are device tensors that stay bound; each step overwrites them. CUDA uses
  `cudaMemcpy` from the runtime the EP already loads; WebGPU uses `OrtEnv.CopyTensors`. Rebinding a host tensor
  would make ORT copy it synchronously at bind time.
- **fp16 range.** Qwen3 has "massive activations": in code-predictor layer 2 the gate·up product reaches about
  1.5·10⁵, above the fp16 maximum of 65 504. The CPU EP upcasts internally, but CUDA computes in real fp16 and
  produced NaN. The exporter folds two scales into the weights, so the result is exactly the same model at no
  runtime cost:
  - the residual stream is scaled by 1/4, through the embeddings, `o_proj` and `down_proj`, with the RMSNorm eps
    scaled by 1/16;
  - the MLP product is scaled by 1/8, through `up_proj` and `down_proj`.
- **fp32 on CUDA.** Not supported: ORT's CUDA GroupQueryAttention is fp16-only, and an fp32 graph falls back
  to CPU attention with copies that break the in-place cache. The engine refuses it with a clear message.
- **CUDA graphs.** The code predictor's 15 fixed-shape steps per frame are captured once per input shape
  (`gpu_graph_id`) and replayed. `total_sequence_length` is pinned to the cache capacity and masking comes from
  `seqlens_k`; the logits are identical.
- **One Run per frame (`cp_frame.onnx`).** `tools/export/build_cp_frame.py` unrolls all 15 code-predictor steps
  into one graph that shares the weights, with the 15 heads and codec embeddings as initializers and the
  sampling (temperature → top-50 → inverse-CDF draw from a host uniform) done in the graph. The engine sends the
  talker state plus 15 uniforms and gets back the 15 codes and the sum of their embeddings: one Run instead of
  15, and no host round trip per codebook. It draws the same random numbers as the per-step sampler, so codes
  are identical for a seed (`check_cp_frame.py`, `compare-frame`). Other top-k / top-p settings fall back to the
  per-step graph. `--no-frame-graph` turns it off.
- **CUDA GroupQueryAttention cost on Turing.** Measured with `qwen3tts bench-graph` on single-op and ablated
  graphs (`op_bench.py`, `lm_variants.py`): one GQA call costs ~44 µs at short context, and its decode kernel
  scales with the KV buffer's *capacity*, not only with the tokens in it. A talker cache reserved for the longest
  utterance (1 600 positions) added 2.2 ms per step; at a real past of 1 500 tokens a step took 22.6 ms.
- **Talker: KV buckets + CUDA graph.** The talker cache now starts at 256 positions and doubles (256·2^k) when
  full; the rows are moved per head with `cudaMemcpy2D`. Each bucket keeps its own buffers and its own CUDA graph
  (`gpu_graph_id = 8·bucket + seq`), so a grown cache is captured once and replayed afterwards. Talker
  10.6 → 6.3 ms per frame, RTF 0.42 → 0.36. Codes are identical.
- **Talker without GroupQueryAttention (`talker_explicit.onnx`, CUDA default).** `tools/export/explicit_talker.py`
  rewrites every GQA node of an existing `talker.onnx` (the weights stay in `talker.onnx.data`): q and k go
  through `RotaryEmbedding` at `position_ids`, k and v are written into the cache with `ScatterND` (cache input
  and output bound to the same buffer, layout unchanged, so buckets and row moves still apply), then
  `FusedMatMul` (transB, scale) → `+ attn_bias` → `Softmax` → probabilities × V. The last product has a tiny
  output and a reduction over the whole capacity, which cuBLAS runs on a few thread blocks (23 ms per step at
  2048); the exporter splits the keys into chunks of 128 as batch entries and sums them (split-K by hand).
  Captured step: 6.4 → 4.9 ms at capacity 256, 9.0 → 6.1 ms at 2048; a ~38 s paragraph went from 9.3–10.2 to
  6.2–6.9 ms per talker step and from RTF 0.32–0.34 to 0.28–0.29. Logits match the GQA graph to fp16 noise.
  `Q3_TALKER=talker.onnx` selects the GQA graph.
- **Prompt: prefix cache and 4-row runs.** ORT's CUDA `MatMulNBits` is fast up to 4 rows and then switches path:
  a talker run costs 4.9 / 6.7 / 9.6 ms for 1 / 2 / 4 rows and 110 ms for 8. The prompt therefore runs in pieces of
  at most 4 rows (each a captured graph, `LmRunner.MaxRowsPerRun`, `Q3_ROWS`). Its constant part (role tokens and
  the language/speaker codec tags) is computed once per speaker and language, kept on the device and copied into
  the cache at the next utterance (`SavePrefix` / `RestorePrefix`, `Q3_PREFIX=0` turns it off).
  `qwen3tts prefix-check` compares the logits with and without it.
- **One generation thread.** ORT's CUDA EP keeps captured CUDA graphs and its cuBLAS/cuDNN handles per calling
  thread. Generation used to start a new thread for every utterance, so the talker and code-predictor graphs were
  captured again for every sentence (~200 ms of the first audio). The engine now runs all generation on one
  long-lived thread.
- **Memory a captured graph does not own.** The session arena treats a captured graph's intermediate tensors as
  free between runs, so a tensor allocated from it after capture can share their memory and be overwritten by
  every replay. Anything that must keep its content across runs in graph mode (saved prefixes, KV buckets
  allocated later, code-predictor heads) is allocated with `cudaMalloc` outside the arena. Device-to-device
  `cudaMemcpy2D` returns before it finishes, so row moves end with `cudaDeviceSynchronize`.
- **Code predictor without GroupQueryAttention (`cp_frame_explicit.onnx`, CUDA default).**
  `build_cp_frame.py --attn explicit` exploits the predictor's fixed positions (0…16): RoPE × the attention
  scale becomes a constant 128 × 128 matrix per step, and the cache lives inside the graph as `Concat`ed K^T
  `[8,128,T]` and V `[8,T,128]` followed by MatMul → Softmax → MatMul (step 0 has a causal mask). This replaces
  15 × 5 GQA kernels per frame with plain GEMMs: predictor 15.0 → 12.9 ms per frame, gate RTF 0.37 → 0.30–0.32,
  CER/WER within the seed noise of the GQA graph (quality gate section). On WebGPU it is slower (34.8 vs
  22.1 ms per frame) than the captured static graph, so WebGPU keeps `cp_frame_static.onnx`. `Q3_FRAME=<file>`
  overrides the choice.
- **WebGPU graph capture (`cp_frame_static.onnx`).** WebGPU capture requires GroupQueryAttention to update a
  shared past/present buffer. ORT's planner does not alias them for the plugin WebGPU EP, so the static build
  makes one capacity-17 cache per layer a graph input (`kv.*`) and every step's `present` a graph output, and
  `CpFrameRunner` binds them all to the same device buffer. A `Pad` was also replaced (no WebGPU kernel). The
  ~1 700-node frame is then recorded once and replayed: 42 → 22 ms/frame at int8 and 46 → 19 ms at int8-fp16
  (GTX 1660 Ti), with codes identical to the CPU.
- **ORT 1.32 options in use.** WebGPU: `enableMatmulFp32Accumulation=1` (fp16 logit error 6.8 → 1.9 in the
  talker, 2.0 → 0.2 in the code predictor, at no measurable cost), `enableInt64=1` (keeps the int64 index ops on
  the GPU), `enableGraphCapture` for the frame graph. `--ep-opt k=v` and `--session-config k=v` pass any other
  option. The new GQA `q_norm`/`k_norm` fusion (`build_lm_onnx.py --qk-norm gqa`) works on CUDA/WebGPU only and
  gave no measurable gain here, so it is not the default.
- **WebGPU and the codec decoder.** WebGPU EP 0.6 leaves the vocoder's ConvTranspose and Sin (SnakeBeta) on the
  CPU, and the process fail-fasts (0xC0000409) at the first WebGPU→CPU hand-off inside that graph. With WebGPU,
  the codec decoder therefore runs on the CPU EP; the LM stays on the GPU. Override with
  `--decoder-backend webgpu` once the EP is fixed.
- **WebGPU fp16.** It computes in half precision; with fp32 matmul accumulation the logit error drops to ~0.2–2.
  The default is int8 weights with fp32 compute, which scored best in the Parakeet gate.
- **CPU.** The LM and the decoder run at the same time, so the physical cores are split evenly between them and
  the decoder's threads do not spin. Two spinning pools on all cores made the CPU run about 1.7× slower.

## CPU quality: what went wrong with int8 and how the weights were fixed

fp32 is the reference. Old int8 was audibly off in intonation, and int4 is clearly worse. The cause is in the
model itself: Qwen3 has **massive activations**, a few channels that are thousands of times larger than the
rest. Measured at the `down_proj` input, max/median reaches 10 110× in the talker and 116 059× in the code
predictor (peak 1.8·10⁵).

On CPU, MatMulNBits with `accuracy_level 4` also quantizes the **activations** to int8, per block of 32 (that is
what makes it fast on AVX2). One huge channel in a block forces a coarse step, and the 31 normal channels next
to it fall to a few levels. The weights are fine; the activations lose the detail, and prosody (pitch, timing)
is the first thing that suffers. `accuracy_level 1` (fp32 activations) avoids this but is about 40× slower on
this CPU.

The fix is **SmoothQuant folded into the weights**, which gives the same fp32 model with a better range:

- For every quantized MatMul input channel `j`, `s_j = sqrt(max|X_j| / max|W_j|)` (α = 0.5), from calibration
  on real RU/EN prompts.
- The input is divided by `s` where it is produced: RMSNorm γ for `qkv`/`gate_up`, `up_proj` rows for
  `down_proj`, `v_proj` rows for `o_proj` (one `s` per GQA head group, so the shared V heads stay consistent).
- The MatMul weight rows are multiplied by `s`.

The fp32 output stays the same (to rounding), but activation outliers shrink by orders of magnitude, and the
weights absorb them. Weights quantize well per block anyway. On top of that, the talker `lm_head` stays fp32
and the block size is 16.

Teacher-forced on full EN and RU references, against fp32 (KL at T = 0.9, top-1 = same argmax as fp32):

| Model | Talker KL | Talker top-1 | Code predictor KL |
|---|---|---|---|
| int8 (old, unsmoothed, b32) | 0.0016 | 0.959 | 0.0061 |
| int8-fast (smoothed, b32) | 0.0011 | 0.966 | 0.0040 |
| **int8 (smoothed, b16, fp32 talker head), ORT default** | **0.0007** | **1.000** | **0.0027** |
| int4 (EN, 40 frames) | 0.098 | — | 0.52 |

int4 error is spread over every layer, so excluding single layers does not fix it. For quality close to fp32,
int4 is not an option.

Rebuild everything with `tools/export/build_cpu_int8.ps1`.

## CPU speed: why this laptop cannot reach realtime at fp32-like quality

Every 80 ms frame reads all weights once for the talker step and 15 times for the code predictor: about
**2.15 GB per frame** at int8 (about 4 GB at fp32). The i7-10750H has measured peak read bandwidth of about
33 GB/s (dual-channel DDR4-3200), so int8 needs at least 65 ms per frame for memory alone, before compute and
the decoder sharing the same bus. In practice:

| CPU, 6 cores | Talker ms/step | Code predictor ms/frame | RTF in the engine |
|---|---|---|---|
| int8, per-step code predictor | 42 | 101 | 1.83 |
| int8, frame graph, 4 LM + 2 decoder threads | 36 | 87 | 1.60 |
| q8 native engine, 4 LM + 2 decoder threads | 26 | 62 | 1.17 |
| q6 native engine (6-bit predictor), same threads | 26 | 49 | 0.95–0.98 (short runs; ~1.5 at the sustained power limit) |
| **q6, row-pair kernel + fused Snake vocoder (default)** | **26** | **39–49** | **~0.95** short runs, **1.2** at the sustained power limit |

The frame graph also halves peak memory (380 MB vs 835 MB: no duplicated prepacked weights). The CPU is
bandwidth-bound: `tools/export/bench_matmul.py` (a chain of M = 1 MatMulNBits at code-predictor shapes)
reaches 22–25 GB/s at 3–4 threads and no more with 6. What was tried to cut bytes, and why it is not the
default:

| Change | Bytes / frame | Quality vs fp32 (teacher-forced) |
|---|---|---|
| ORT int8 b16 | 2.16 GB | talker KL 0.0007, predictor 0.0027 |
| int8 b64 | ~1.9 GB | talker 0.0017, predictor 0.0059 |
| int8 b128 | ~1.8 GB | talker 0.0016, predictor 0.0085 |
| int4 predictor (RTN sym / asym, b16–b32) | ~1.4 GB | predictor KL 0.16–0.30, top-1 0.64 |

A bigger block also coarsens the int8 activation blocks of `accuracy_level 4`, so quality drops 2–3× for
10–15% fewer bytes. int4 on the predictor is two orders of magnitude worse. Realtime on this laptop needs at
most ~1.3 GB per frame, which no tested quantization reaches at fp32-like quality. The native engine (next
section, q6 by default) keeps fp32-like activations and gets closer to the bandwidth limit. Desktop CPUs with more memory
channels or VNNI/AMX will do better with the same models. For realtime near fp32 quality on this laptop, use
the GPU: **CUDA int8-fp16** (RTF 0.28, first audio ~130 ms) or **WebGPU int8** (RTF 0.67).

**Sustained load is limited by power, not bandwidth.** The package counters
(`\Energy Meter(rapl_package0_pkg)\Energy`, read before and after each run) show that this laptop holds about
**35 W** once the turbo budget is spent. Generating one second of audio costs 53–67 J on the CPU (q6 with the
pair kernel and fused Snake; 67–80 J before them), so the sustained RTF is roughly J-per-second ÷ 35: about 1.2.
Sustained realtime would need ~35 % less energy per audio second. Changes are therefore compared by energy per
audio second in alternating A/B rounds, not by wall time alone; the round-to-round spread is ±10 %. Moving
threads between the LM and the decoder (4+2, 5+2, 4+1) changed nothing beyond that noise (60.4, 59.2 and
62.1 J/s over 4 rounds), so the 4+2 split stays.

## Native CPU engine (q8)

ORT has no CPU kernel that reads int8 weights while keeping fp32 activations at full speed: MatMulNBits with
`accuracy_level 4` quantizes the activations too, and `accuracy_level 1` runs at 0.6 GB/s, 36× slower. So the
talker and code predictor on CPU run in C# (`src/Qwen3Tts.Onnx/Native`). The codec decoder stays on ORT.

- **Weights:** int8, fp16 scale per block of 16 (talker) or 32 (predictor and its 15 heads) along K. The talker
  head stays fp32. Tiles are 32 columns × 32 rows of int8 plus their scales, laid out in the order the kernel
  reads them: 508 MB talker, 117 MB predictor. Build with
  `tools\export\export_native.py --talker-block 16 --cp-block 32`.
- **Kernels:** AVX2/FMA. GEMV for one token, with prefetch of the tile 8 ahead. GEMM for the prompt: tiles are
  dequantized to the stack and reused for 2 rows at a time. Activations, norms, RoPE and attention stay
  fp32; the KV cache is fp16 (see below). The work is split over a spinning `WorkerPool` (4 LM threads; the decoder gets 2).
- **Exactness:** `qwen3tts native-check` runs the same inputs through `NativeLm` and through ORT fp32 with
  identically rounded weights (`models/exp/q8ref`). Max |Δlogit| is about 2·10⁻⁴, and the argmax agrees.
  For quantized variants compare against the ONNX folder that `gptq.py` wrote (`--ref models/exp/<variant>`):
  the inputs are random embeddings, on which even int8 already moves the talker logits by ~2.5 against fp32.
- **Attention and KV cache:** the KV cache is fp16 (`Q3_KV=f32` keeps fp32). Two query heads share each KV head,
  and `AttentionPairs` scores both in one pass over the cached keys and accumulates both value sums in registers
  (`Q3_ATTN=slow` selects the old per-head path). At a cache of ~200 positions a talker step reads 45 MB of fp32
  K/V, more than L3, so this is bandwidth: talker attention 2.3 → 1.4 ms per step (fp16 adds 0.03 to the talker's
  max |Δlogit|, whose own int8 error against fp32 is 2–3).
- **q6m (optional):** talker in 6 bits with GPTQ act-order, except layers 1–6 and every `down_proj` (8 bits);
  talker KL 0.0014 against 0.0004 for int8, 485 → 419 MiB, talker −8 % per frame in the engine. It passes the
  gate, but the int8 talker stays the default: the talker decides codebook 0 (the content), and that KL is 3.5× higher.
  Build: `gptq.py quant --graph talker --act-order --act-bits 8 --bits-map "layers.1.=8,…,layers.6.=8,down_proj=8"`,
  then `export_native.py --layout quads --talker-bits 6 --talker-levels …/talker.levels.npz`.

Quality against fp32 (teacher-forced KL, lower is better):

| Weights | Talker KL | Predictor KL |
|---|---|---|
| ORT int8 b16, int8 activations (old default) | 0.0007 | 0.0027 |
| **q8: weight-only int8, talker b16, predictor b32** | **0.0006** | **0.0026** |
| weight-only int8 b16 on both | 0.0006 | 0.0020 |
| weight-only int8 per-channel, no blocks | – | 0.0066 |
| weight-only int4 talker | 0.12–0.14 | – |
| TEAL activation sparsity 10 / 30 / 50 % (predictor) | – | 0.009 / 0.26 / 1.15 |

A frame reads about 1.8 GB: 0.5 GB for the talker step and 15 × 88 MB for the predictor, which reads only the
head of its current step. Speed with 4 threads and nothing else running (`qwen3tts native-bench`):

- talker: 19.5–22 ms per step;
- predictor: 43–53 ms per frame;
- matmuls take more than 90 % of that time.

The kernel streams weights at 25–30 GB/s sustained. That is the practical limit of this laptop's memory
(33 GB/s in short bursts). Inside the engine the LM slows to about 88 ms per frame, because the decoder costs
about 0.5 s of CPU per second of audio and competes for the same cores and memory bus. That is why CPU streaming
runs at RTF 1.17 and not below 1.

What the remaining gap is made of (7 s English utterance, `Q3_PROF=1 qwen3tts say ...` prints the LM split):

| Decoder on | RTF | LM time in Run, 88 frames |
|---|---|---|
| CPU, 2 threads (default) | 1.09–1.23 | 7.6–8.3 s (matmul 6.9–7.5 s) |
| CUDA (`--decoder-backend cuda`) | 0.94–1.03 | 6.8–7.1 s (matmul 6.1–6.3 s) |

Sampling and everything outside the LM's Run cost under 1 %. The CPU decoder slows the LM by 12–15 %. Even with
no decoder on the CPU, the LM alone needs ~75–80 ms per 80 ms frame: under sustained load the memory delivers
about 24 GB/s, not the 30 GB/s of a short benchmark.

The vocoder (`codec_post_stream`, 2 threads, chunks of 8 frames) costs 0.45–0.50 s per second of audio. Where
the time goes:

| Ops | Share of vocoder time | Note |
|---|---|---|
| Conv | 55 % | already ~200 GFLOPS on 2 threads (~80 % of fp32 peak) |
| ConvTranspose | 15 % | |
| Snake: Sin, Pow, Mul, Add | 25 % | ORT's Sin is not vectorized (2 ns per element) |

Dynamic int8 convolutions (`ConvInteger`) are 13× slower and give only 21 dB SNR. The Intel UHD iGPU could take
the decoder over WebGPU, but its 2020 driver fails `D3D12CreateDevice`, and there is no Vulkan runtime.

Fewer bits for the code predictor (teacher-forced KL against fp32, RTN with fp16 scales, fp32 activations):

| Code predictor weights | Predictor KL | Top-1 | Bytes per frame |
|---|---|---|---|
| int8 b32 (q8) | 0.0026 | – | 1.8 GB |
| 6-bit b32 | 0.021 | 0.835 | ~1.5 GB |
| 5-bit b16 | 0.068 | 0.738 | ~1.4 GB |
| 5-bit b32 | 0.089 | 0.715 | ~1.3 GB |
| int4 b16 on the MLP only | 0.148 | 0.633 | ~1.4 GB |

The predictor loses quality quickly below 8 bits. Its error grows with codebook depth: KL 0.005 on codebook 1,
0.034 on codebook 15, at 6 bits.

### q6: 6-bit code predictor

`export_native.py --cp-bits 6 --dst models\qwen3-tts-0.6b-cv\q6` packs the predictor body into 6 bits per weight.
Each 32×32 tile is stored as q + 31 in two planes: 512 bytes of nibbles, then 256 bytes of top bits. The 15 heads
and the talker stay int8. q6 is the CPU default; `--precision q8` selects the all-int8 engine.

The shipped `q6` (since 2026-12-08) is built from GPTQ levels instead of rounding (`tools/export/gptq.py`):
Hessians H = XᵀX of every projection input over 20 sampled calibration phrases (`calib_generate.py`, `gptq.py
collect`), rows rounded in order of decreasing activation energy with the error carried to the remaining rows
(`--act-order`), and `layers.2.down_proj`, whose input has one channel near 1.5·10⁵, kept at 8 bits. Single-token
steps quantize the activations to int8 per 32-block and run `vpmaddubsw` on register-unpacked 6-bit quads
(`--layout quads`). Predictor KL against fp32 (teacher-forced, held-out phrases): RTN6 0.0196 → GPTQ6 0.0110 →
act-order 0.0096 → + L2 down_proj 8-bit, with int8 activations, **0.0080**. 5-bit GPTQ stays at 0.028 (rejected),
and SmoothQuant (`--smooth`, exact) helps only for that one matrix. `q6rtn` is the previous RTN build.
```
gptq.py quant --graph code_predictor --method gptq --bits 6 --block 32 --act-order --act-bits 8 \
    --bits-map layers.2.down_proj=8 --hess models/exp/hess_cp.npz --src …/fp32 --dst models/exp/cp6_d8
export_native.py --layout quads --cp-bits 6 --levels models/exp/cp6_d8/code_predictor.levels.npz --dst …/q6
```

- **Size:** the predictor file is 97 MB instead of 117 MB. One predictor step reads 66 MB instead of 86 MB.
- **Kernel:** it unpacks each tile to int8 in L1 with AVX2 (no gathers) and runs the int8 loop. Its output is
  bit-identical to an int8 file holding the same 6-bit levels (`--int8-container`): greedy codes and WAV match.
- **Quality:** it passes the Parakeet gate. CER and WER are within noise of q8, and the F0 spread is closer to
  the reference (table below).
- **Speed:** the unpacking makes the kernel compute-bound. It reaches about 28 GB/s of packed weights on 4
  threads, so in a clean benchmark q6 is no faster than q8. Inside the engine, where the decoder takes part of the
  memory bandwidth, the predictor drops from ~55 to ~49 ms per frame.

| 7–29 s utterance, `say` | q8 | q6 |
|---|---|---|
| RTF, short runs | 1.08–1.09 | **0.95–0.98** |
| RTF, 29 s utterance, first run | – | **0.96** |
| RTF, the same run repeated at once | – | 1.69 |

The last row is the laptop's power limit, not the model. For about 30 s the CPU runs on its turbo budget. After
that the package falls to its sustained limit, and the memory bandwidth falls with the clocks. The battery of
this machine reads 0 %, which may lower the limit further. In the gate's back-to-back runs, both q6 and q8
measure about RTF 1.5. With the decoder on CUDA, back-to-back 29 s runs stay at RTF 0.91–1.18. So under the
sustained limit, the bottleneck is the shared CPU power budget, and most of it goes to the vocoder's FMA-heavy
convolutions.

### Row-pair tiles: int16 activations for single-token steps

`export_native.py --layout pairs` (used for the shipped `q6`) stores each 32-wide tile with two rows interleaved,
so one 32-byte load holds 16 weights from row *k* and 16 from row *k+1*. For M = 1 steps the activation vector is
quantized per 32-block to int16 (scale = max|x| / 32767) and the kernel uses `vpmovsxbw` + `vpmaddwd`: each
instruction multiplies two rows by their two activations and adds the pair in int32, half the work of the int8 ×
fp32 FMA loop. The prefill GEMM unpacks pairs back to row-major and stays fp32. The rounding error of 16-bit
activations is far below the 6-bit weight error: greedy codes match the row-layout file, and the gate passes.

- `native-bench`: predictor 42.2 → 37.8 ms per frame at q8 (34 GB/s, the bus limit), 45.2 → 39.3 ms at q6.
- Energy: 52.7–67 J per audio second vs 54–67 J for q6 rows (same rounds). The kernel is less compute-bound, so
  the gain shows mostly at the turbo clocks.

### Vocoder: fused SnakeBeta custom op

The codec decoder's 29 SnakeBeta activations are a chain of about five element-wise ONNX ops each over large
tensors, all memory-bound. `tools/export/fuse_snake.py` writes `codec_post_stream_snake.onnx` with each one as a
single op `qwen3tts.Snake` (y = x + 1/β · sin²(αx), with α and 1/β precomputed). The kernel is written in C#
(`CustomOps.cs`): it registers an `OrtCustomOp` through the ORT C API function table, with
`[UnmanagedCallersOnly]` callbacks, `TensorPrimitives` for the math, and ORT's own thread pool
(`KernelContext_ParallelFor`). No native DLL is needed, so the project still uses only Microsoft's ORT packages.

- Used when the decoder runs on the CPU EP and the file exists; `Q3_SNAKE=0` turns it off.
- `qwen3tts decoder-check`: SNR 127.6 dB against the original graph (float rounding only).
- **Winograd convolutions (opt-in, `Q3_WINO=1`).** 75 % of the vocoder's multiplies are k=7 convolutions.
  `tools/export/wino_vocoder.py` writes `codec_post_stream_wino.onnx`, where each of them is Winograd F(4,7)
  (F(6,7) at 96 channels) built from ONNX ops (`winograd.py`): a depthwise input transform, one grouped 1×1 GEMM
  per transform point, and a MatMul back; dilations 3 and 9 are split into the batch as phases, with zero padding
  to whole tiles, so any chunk length works. 10 multiplies per 4 outputs instead of 28: ×1.4–3.2 per convolution,
  95.7 dB against the original graph, vocoder CPU time 0.41–0.45 → 0.34–0.36 s per audio second. It is not the
  default because nothing gets faster end to end: the vocoder is off the critical path. On the CPU the
  transformed tensors of the high-rate stages exceed L3, and the extra DRAM traffic slows the memory-bound LM by
  as much as the vocoder saves (RTF 0.98 vs 1.01, same J per second); with WebGPU the GPU LM sets the pace
  (RTF 0.728 vs 0.725). Int16 convolutions would not help either: without VNNI, `vpmaddwd` + `vpaddd` give the
  same 16 MAC per cycle as fp32 FMA.
- Decoder time per audio second at chunk 16: 0.57 → 0.45 s. Convolutions are now 67 % of the vocoder, and MLAS
  already runs them at ~80 % of the FMA peak.

### Fewer codebooks (optional, lossy)

Codebooks 1–15 are residuals (RVQ): each adds finer detail. `--codebooks K` (`TtsRequest.Codebooks`, or `Q3_CB`)
generates only the first K, so the code predictor runs K − 1 steps instead of 15, about 1.8 ms less per frame per
dropped codebook in the engine. The decoder leaves the rest out (code 2048, a zero row added to the codec tables by
`tools/export/codec_zero_code.py`; codes 0–2047 decode exactly as before). The talker, which was trained on the sum of
all 16 embeddings, gets the mean embedding of each missing codebook (`Q3_CB_FILL=zero` adds nothing, which is worse).
Only the CPU engine and the per-step ORT path use it; the CUDA/WebGPU frame graphs always compute all 16.

Codec alone (reference codes decoded with and without the last codebooks, `tools/export/drop_cb.py`): log-mel
distance to the full decode 1.0 / 1.4 / 2.0 / 2.7 / 3.6 dB for K = 15 / 14 / 12 / 10 / 8. By ear K = 10–12 sounds
like 16, K = 8 has slight artifacts.

In the generation loop the talker reacts to the incomplete input (CPU q6, Parakeet gate and 48 sampled phrases):

| K | CER | Speech length vs 16 | Predictor ms/frame | Time for the same text |
|---|---|---|---|---|
| 16 | 0.63 % | – | 51 | 100 % |
| 12 | 1.11 % | +11 % | – | about the same |
| 10 | 1.11 % | +12 % | 33 | **−16 %** |
| 8 | 10.5 %, one runaway | +85 % | 34 | fails |

The speech gets about 10 % slower, which eats most of the per-frame gain. A larger run (48 phrases per setting, Parakeet)
also shows broken phrases: K = 16 — 0 (mean CER 1.06 %), K = 12 — 4 of 48 with CER > 10 % including one English
phrase that never ended (3.11 %), K = 10 — 3 of 48 including one fully garbled (2.84 %). K = 8 breaks the talker.
**Not recommended**; off by default.

## Quality gate (Parakeet ASR)

`tools/eval/gate.py` checks quality and streaming speed in a few minutes. `qwen3tts asr-set --quick` streams 6
sentences (3 EN, 3 RU) × 2 seeds per config. The WAVs are transcribed with Parakeet Ultra int4 (`WerEval` from
nemotron-speech-csharp) and scored by `tools/eval/asr_score.py`:

- normalized CER/WER;
- F0 spread, the std of log-pitch in semitones, as an intonation proxy;
- runaway utterances, where the end-of-speech token is missed.

The reference is WebGPU fp32 (24 utterances, `gate.py --make-ref`): CER 1.35 %, WER 2.65 %, F0 spread 4.82 st.
A config passes with CER ≤ reference + 2 points, F0 spread within −12 % … +15 %, and no runaway.

```powershell
tools\.venv\Scripts\python.exe tools\eval\gate.py --name gpu --matrix "webgpu:int8;cuda:int8-fp16"
```

| Config | Stream RTF | First audio | Talker ms/f | Predictor ms/f | CER | WER | F0 spread | Verdict |
|---|---|---|---|---|---|---|---|---|
| **cuda-int8-fp16 (default: explicit talker, prefix cache, 4-row prompt runs, one generation thread)** | **0.280–0.284** | **122–134 ms** | 6.7–7.0 | 14.8–15.2 | 0.48 % | 0.76 % | +8.5 % | PASS ×3 |
| cuda-int8-fp16, GQA talker + whole prompt, one generation thread | 0.290 | 168 ms | 7.6 | 14.8 | 1.59 % | 3.79 % | +10.7 % | PASS |
| cuda-int8-fp16 (KV buckets, graph, explicit frame) | 0.30–0.32 | 268–313 ms | 7.6–8.5 | 16.1–16.4 | 0.48–1.59 % | 1.52–3.79 % | +1.8 … +13.7 % | PASS ×3 |
| cuda-int8-fp16, GQA frame, KV buckets + graph | 0.34–0.37 | 283–327 ms | 7.9–8.5 | 18.6–19.6 | 0.48–1.75 % | 0.76–3.79 % | −15.1 … +7.8 % | 2 PASS, 1 FAIL (F0) |
| cuda-int8-fp16, before (GQA, fixed cache) | 0.40 | 265 ms | 10.9 | 20.5 | 0.48 % | 0.76 % | 5.19 (+7.8 %) | PASS |
| webgpu-int8 (default) | **0.67** | 307 ms | 26.1 | 23.0 | 0.00 % | 0.00 % | 5.24 (+8.7 %) | PASS |
| webgpu-int8-fp16 | **0.65** | 198 ms | 24.4 | 22.2 | 1.11 % | 3.03 % | 4.70 (−2.5 %) | PASS |
| webgpu-fp32 | **0.85** | 249 ms | 23.7 | 40.0 | 0.79 % | 1.52 % | 5.01 (+4.0 %) | PASS |
| cpu-q8 | **1.17** | 434 ms | 25.7 | 62.4 | 0.48 % | 1.52 % | 5.36 (+11.2 %) | PASS |
| cpu-int8 (ORT) | 1.73 | 617 ms | 37.7 | 94.6 | 0.95 % | 2.27 % | 4.92 (+2.2 %) | PASS |
| cpu-q6, row layout | 1.51* | 540 ms | 30.8 | 83.3 | 0.79 % | 2.27 % | 4.76 (−1.1 %) | PASS |
| cpu-q6rtn (RTN 6-bit predictor, row pairs + fused Snake) | 1.22* | 469 ms | 26.1 | 66.7 | 0.79 % | 1.52 % | 5.11 (+6.0 %) | PASS |
| cpu-q6g (GPTQ6 predictor, int8-activation quads) | 1.04 | 436 ms | 24.8 | 53.4 | 0.48 % | 0.76 % | 4.63 (−3.9 %) | PASS |
| **cpu-q6 (default: GPTQ6 act-order, L2 down_proj 8-bit, quads, fp16 KV)** | 1.28† | 633 ms | 29.4 | 65.8 | 0.63 % | 1.52 % | 4.86 (+1.0 %) | PASS |
| cpu-q6m (q6 + talker 6/8-bit) | 1.32† | 545 ms | 27.8 | 70.8 | 1.75 % | 3.79 % | 4.52 (−6.2 %) | PASS |

The four configs took 213 s (generation 181 s, ASR 26 s); CPU alone took 109 s. Before this round, WebGPU fp32
ran at RTF 1.20 (and 1.30 in the full test), and CPU int8 at 1.83. The CPU rows come from a separate run
(`gate.py --name cpu-q8b --matrix "cpu:q8,int8"`, 195 s), where ORT int8 measured 1.73. F0 spread is noisy at this
sample size: an earlier q8 run with a block-32 talker gave −10.2 %.

\* `gate.py --name cpu-q6 --matrix "cpu:q6,q8"` (207 s) ran with the laptop at its sustained power limit, where q8
also measured 1.50. Speed for q6 is in the q6 section. The quality columns do not depend on the power state: the
same seeds give the same codes.
† Measured after hours of load (thermal limit): q6g ran at 1.25 in the same state. Compare speed with the
alternating energy runs, not across gate runs.

With one generation thread the other backends start faster too (same codes, gate `all-after`): WebGPU int8 RTF
0.639, first audio 297 ms; CPU q6 RTF 1.21, first audio 483 ms (633 ms in the row above).

The two new CUDA rows ran three times each with different seeds (`asr-set --seed-base 1000/2000/3000`,
`gate.py --name cuda-exp-s2000`, …). The same graph moves between CER 0.48 % and 1.75 % and between F0 −15 % and
+14 % across seed sets: at 12 utterances one misread word changes WER by ~0.8 points. The explicit and GQA frames
are within that noise (the fp32 reference itself is CER 1.35 %), and the one FAIL was the GQA graph.

## Results

See the newest `results/<stamp>/report.md`.

<!-- RESULTS -->
Latest full run: `results/20261207-190722` (all checks passed). Each config has `en_short`, `ru_short`,
`en_long` and `ru_long` WAVs (sampled, streamed), plus greedy WAVs. Mean RTF over the 4 streamed cases (below 1
means faster than realtime) and time to first audio:

| Config | RTF | First audio | Note |
|---|---|---|---|
| cpu-fp32 | 3.57 | 0.82–1.11 s | reference quality; greedy matches PyTorch exactly |
| cpu-int8 (smoothed) | 1.75 | 0.63–0.93 s | close to fp32 (see the quality table) |
| cpu-int4 | 1.13 | 0.45–0.69 s | `ru_long` ran on to 291 frames (23 s): int4 drifts |
| cuda-fp16 | 0.74 | 0.29–0.32 s | |
| **cuda-int8-fp16** | **0.40** | **0.21–0.24 s** | realtime with quality close to fp32 |
| cuda-int4-fp16 | 0.33–0.76 | 0.20–0.49 s | `ru_short` ran on to 243 frames (19 s) |
| webgpu-fp32 | 1.30 | 0.52–0.72 s | |
| webgpu-int8 | 1.18 | 0.60–0.85 s | |
| webgpu-fp16 | 1.44 | 0.40–0.57 s | |

In every config, streamed audio matches one-shot decoding to within 6·10⁻⁶. The int4 overruns on both backends
are the same quality loss the KL numbers show: the model misses the end-of-speech token and keeps talking.


## License

Apache License 2.0 (`LICENSE`). The Qwen3-TTS models this engine converts and runs are released by the Qwen team under the
Apache License 2.0 as well (`NOTICE`).

