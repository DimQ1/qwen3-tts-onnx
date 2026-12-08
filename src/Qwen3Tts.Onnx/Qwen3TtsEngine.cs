using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Threading.Channels;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Qwen3Tts.Onnx.Text;

namespace Qwen3Tts.Onnx;

public sealed record TtsRequest
{
    public required string Text { get; init; }
    /// <summary>english, russian, chinese, ... or auto.</summary>
    public string Language { get; init; } = "auto";
    /// <summary>
    /// A built-in speaker (ryan, serena, ...), a voice from voices.json, or an inline mix of built-in speakers such as
    /// "serena:0.6+vivian:0.4" (see <see cref="Voices"/>).
    /// </summary>
    public string Speaker { get; init; } = "ryan";
    /// <summary>Dual-track text streaming: the prompt holds only the first text token and the rest is fed one token per
    /// generated frame (what the model uses for text-streaming input). false = whole text in the prefill (qwen-tts default).</summary>
    public bool StreamingText { get; init; }
    public SamplingOptions Sampling { get; init; } = new();
    public int MaxFrames { get; init; } = 1500;
    /// <summary>
    /// Codebooks to generate per frame, 2..16 (null = Q3_CB or all 16). The code predictor runs Codebooks − 1 steps
    /// instead of 15 (about 3.3 ms per dropped codebook on the CPU); the decoder leaves the other residual codebooks out
    /// (code 2048, a zero row added by tools/export/codec_zero_code.py). Lossy: 10–12 sound close to 16, 8 has audible
    /// artifacts. The CUDA/WebGPU frame graphs always compute all 16 and ignore this (no speed gain there).
    /// </summary>
    public int? Codebooks { get; init; }
    /// <summary>
    /// Style instruction in plain language ("Speak in a calm, flat, neutral tone"), sent as a user turn before the prompt
    /// as qwen-tts does for the 1.7B CustomVoice. Experimental: qwen-tts ignores it for the 0.6B model.
    /// </summary>
    public string? Instruct { get; init; }
}

public sealed record StreamingOptions
{
    /// <summary>Frames (80 ms each) collected before the first audio chunk is decoded.</summary>
    public int FirstChunkFrames { get; init; } = 2;
    /// <summary>Frames per following chunk.</summary>
    public int ChunkFrames { get; init; } = 8;
    /// <summary>Upper bound for later chunks: when the LM runs ahead, everything ready is decoded at once (up to this size).</summary>
    public int MaxChunkFrames { get; init; } = 24;
    /// <summary>Decode audio on a second thread while the LM keeps generating.</summary>
    public bool Pipelined { get; init; } = true;
}

public sealed record AudioChunk(float[] Samples, int Index, long StartSample, double ElapsedMs, bool IsLast);

public sealed class SynthesisStats
{
    public string Backend { get; set; } = "";
    public string Precision { get; set; } = "";
    public int PromptTokens { get; set; }
    public int Frames { get; set; }
    public double AudioSeconds { get; set; }
    public double FirstAudioMs { get; set; }
    public double FirstFrameMs { get; set; }
    public double TotalMs { get; set; }
    public double PrefillMs { get; set; }
    public double TalkerMs { get; set; }
    public double PredictorMs { get; set; }
    public double DecoderMs { get; set; }
    public int Chunks { get; set; }
    public bool HitMaxFrames { get; set; }
    public double Rtf => AudioSeconds > 0 ? TotalMs / 1000.0 / AudioSeconds : double.NaN;
    public List<int[]> Codes { get; } = [];
}

public sealed class EngineOptions
{
    /// <summary>Folder with precision sub-folders (fp32, fp16, int8, int4, ...) produced by tools/export.</summary>
    public required string ModelRoot { get; init; }
    /// <summary>Folder with codec_decoder.onnx.</summary>
    public required string CodecDir { get; init; }
    public Dictionary<ExecutionBackend, string> DefaultPrecision { get; init; } = new()
    {
        // native CPU engine (int8 talker, 6-bit packed predictor, fp32 activations): realtime in short runs (RTF ~0.96 vs 1.08 for q8)
        [ExecutionBackend.Cpu] = "q6",
        [ExecutionBackend.Cuda] = "int8-fp16",
        // smoothed int8 weights, fp32 compute: best Parakeet score of the WebGPU configs and realtime (RTF ~0.67)
        [ExecutionBackend.WebGpu] = "int8",
    };
    /// <summary>Run the codec decoder on another backend than the LM (null = same).</summary>
    public ExecutionBackend? DecoderBackend { get; set; }
    public BackendOptions Backend { get; init; } = new();
    public StreamingOptions Streaming { get; set; } = new();
    /// <summary>Named voices (mixes of the built-in speakers); null = &lt;ModelRoot&gt;/voices.json.</summary>
    public string? VoicesFile { get; set; }
    /// <summary>Pronunciation fixes (whole-word replacements before tokenization, see <see cref="Onnx.Lexicon"/>); null = &lt;ModelRoot&gt;/lexicon.json.</summary>
    public string? LexiconFile { get; set; }
    /// <summary>Use cp_frame.onnx (all 15 code-predictor steps + sampling in one Run) when the folder has it.</summary>
    public bool UseFrameGraph { get; set; } = true;
}

/// <summary>
/// Qwen3-TTS (12 Hz) streaming synthesizer on ONNX Runtime. Talker + code predictor generate 16 codes per 80 ms
/// frame; the causal codec decoder turns them into 24 kHz audio chunk by chunk while generation continues.
/// The execution backend (CPU / CUDA / WebGPU) can be switched at runtime: sessions are rebuilt between utterances.
/// </summary>
public sealed class Qwen3TtsEngine : IDisposable
{
    private readonly EngineOptions _options;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private Runtime? _rt;

    public ExecutionBackend Backend => _rt?.Backend ?? ExecutionBackend.Cpu;
    public string Precision => _rt?.Config.Precision ?? "";
    public string PrecisionFolder => _rt?.Folder ?? "";
    public ModelConfig Config => _rt!.Config;
    public EngineOptions Options => _options;
    public double LastLoadMs { get; private set; }

    private Qwen3TtsEngine(EngineOptions options) => _options = options;

    public static Qwen3TtsEngine Create(EngineOptions options, ExecutionBackend backend, string? precision = null)
    {
        var e = new Qwen3TtsEngine(options);
        e.SwitchBackend(backend, precision);
        return e;
    }

    /// <summary>Rebuilds all sessions on another execution provider / precision. Waits for a running synthesis to finish.</summary>
    public void SwitchBackend(ExecutionBackend backend, string? precision = null)
    {
        _gate.Wait();
        try
        {
            var sw = Stopwatch.StartNew();
            _rt?.Dispose();
            _rt = null;
            var folder = precision ?? _options.DefaultPrecision[backend];
            _rt = new Runtime(_options, backend, folder);
            LastLoadMs = sw.Elapsed.TotalMilliseconds;
        }
        finally { _gate.Release(); }
    }

    public IReadOnlyCollection<string> Speakers => _rt!.Config.Speakers.Keys.ToList();
    /// <summary>Named voices from voices.json (mixes of the built-in speakers).</summary>
    public IReadOnlyCollection<VoiceDef> Voices => _rt!.NamedVoices.Values.ToList();
    /// <summary>The text as the model gets it, after the pronunciation lexicon.</summary>
    public string ApplyLexicon(string text) => _rt!.Lexicon.Apply(text);
    public IReadOnlyCollection<string> Languages => [.. _rt!.Config.Languages.Keys, "auto"];
    public IReadOnlyList<int> Tokenize(string text) => _rt!.Tokenizer.Encode(text);

    /// <summary>Streams audio chunks while the model generates. <paramref name="stats"/> is filled as synthesis progresses.</summary>
    public async IAsyncEnumerable<AudioChunk> StreamAsync(TtsRequest request, SynthesisStats? stats = null,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        await _gate.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            var rt = _rt ?? throw new InvalidOperationException("Engine is not loaded.");
            stats ??= new SynthesisStats();
            await foreach (var c in rt.StreamAsync(request, _options.Streaming, stats, ct).ConfigureAwait(false))
                yield return c;
        }
        finally { _gate.Release(); }
    }

    /// <summary>Non-streaming convenience wrapper: returns the whole waveform.</summary>
    public async Task<(float[] Audio, SynthesisStats Stats)> SynthesizeAsync(TtsRequest request, CancellationToken ct = default)
    {
        var stats = new SynthesisStats();
        var all = new List<float>();
        await foreach (var c in StreamAsync(request, stats, ct)) all.AddRange(c.Samples);
        return (all.ToArray(), stats);
    }

    /// <summary>One-shot (non-streaming) decode of a whole code sequence - used to verify chunked streaming output.</summary>
    public float[] DecodeCodes(IReadOnlyList<int[]> frames)
    {
        _gate.Wait();
        try { return _rt!.Decoder.Decode(frames, 0, frames.Count, 0); }
        finally { _gate.Release(); }
    }

    public void Dispose() { _rt?.Dispose(); _gate.Dispose(); }

    // ------------------------------------------------------------------------------------------------------------

    private sealed class Runtime : IDisposable
    {
        public ExecutionBackend Backend { get; }
        public string Folder { get; }
        public ModelConfig Config { get; }
        public Qwen2Tokenizer Tokenizer { get; }
        private readonly EmbeddingTables _emb;
        private readonly IDecoderLm _talker;
        private LmRunner? _cp;
        /// <summary>Native CPU engine (precision folder with *.q8.bin): code predictor and its threads.</summary>
        private readonly Native.NativeLm? _nativeCp;
        private readonly Native.WorkerPool? _pool;
        private readonly Func<LmRunner> _cpFactory;
        private readonly CpFrameRunner? _frame;
        /// <summary>Top-k baked into cp_frame.onnx (build_cp_frame.py --top-k).</summary>
        private const int FrameTopK = 50;
        private readonly StreamingCodecDecoder _stream;
        private readonly SessionOptions _decoderOptions;
        private readonly string _codecDir;
        private CodecDecoder? _oneShot;
        public CodecDecoder Decoder => _oneShot ??= new CodecDecoder(Path.Combine(_codecDir, "codec_decoder.onnx"), _decoderOptions, Config.NumCodeGroups, Config.SamplesPerFrame);
        private OrtValue[] _heads = [];
        private readonly int _h;
        public Dictionary<string, VoiceDef> NamedVoices { get; }
        public Lexicon Lexicon { get; }

        /// <summary>
        /// One long-lived thread runs every utterance's generation. ORT's CUDA EP keeps captured CUDA graphs (and its
        /// cuBLAS/cuDNN handles) per calling thread: with a new thread per utterance, the talker and code-predictor
        /// graphs were captured again for every sentence (~200 ms of the first audio, measured on a GTX 1660 Ti).
        /// </summary>
        private readonly System.Collections.Concurrent.BlockingCollection<Action> _work = new();
        private Thread? _worker;

        private Task OnWorker(Action a)
        {
            _worker ??= StartWorker();
            var done = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            _work.Add(() => { try { a(); done.SetResult(); } catch (Exception ex) { done.SetException(ex); } });
            return done.Task;
        }

        private Thread StartWorker()
        {
            var t = new Thread(() => { foreach (var a in _work.GetConsumingEnumerable()) a(); }) { IsBackground = true, Name = "qwen3tts-generate" };
            t.Start();
            return t;
        }

        public Runtime(EngineOptions o, ExecutionBackend backend, string folder)
        {
            Backend = backend;
            Folder = folder;
            var dir = Path.Combine(o.ModelRoot, folder);
            Config = ModelConfig.Load(dir);
            NamedVoices = Onnx.Voices.Load(o.VoicesFile ?? Path.Combine(o.ModelRoot, "voices.json"));
            Lexicon = Onnx.Lexicon.Load(o.LexiconFile ?? Path.Combine(o.ModelRoot, "lexicon.json"));
            _h = Config.HiddenSize;
            Tokenizer = Qwen2Tokenizer.Load(dir);
            _emb = new EmbeddingTables(Config);
            // CPU core budget: the LM and the codec decoder run concurrently (generator and decoder threads).
            // When both are on the CPU, split the cores evenly (decoder threads do not spin), instead of
            // two spinning pools of all cores fighting each other.
            var decBackendEarly = o.DecoderBackend ?? (backend == ExecutionBackend.WebGpu ? ExecutionBackend.Cpu : backend);
            int cores = o.Backend.CpuThreads > 0 ? o.Backend.CpuThreads : OrtBackends.PhysicalCores;
            bool shareCpu = backend == ExecutionBackend.Cpu && decBackendEarly == ExecutionBackend.Cpu && cores > 3;
            // a third of the cores for the decoder: the LM is memory-bound and its int8 kernels scale best on 4 of 6 cores
            int decThreads = shareCpu ? (o.Backend.DecoderThreads > 0 ? Math.Min(o.Backend.DecoderThreads, cores - 1) : Math.Max(1, cores / 3)) : cores;
            int lmThreads = shareCpu ? cores - decThreads : cores;
            var nativeTalker = Path.Combine(dir, "talker.q8.bin");
            if (File.Exists(nativeTalker))
            {
                // Native CPU engine (tools/export/export_native.py): weight-only int8 with fp32 activations in our own
                // AVX2 kernels, ~1.77 GB read per frame instead of 2.16 GB and no per-node runtime overhead.
                if (backend != ExecutionBackend.Cpu)
                    throw new NotSupportedException($"'{folder}' is the native CPU engine; use it with the CPU backend.");
                if (!Native.Q8Matrix.Supported) throw new PlatformNotSupportedException("The native CPU engine needs AVX2 and FMA.");
                _pool = new Native.WorkerPool(lmThreads);
                _talker = new Native.NativeLm(nativeTalker, _pool);
                _nativeCp = new Native.NativeLm(Path.Combine(dir, "code_predictor.q8.bin"), _pool);
                _nativeCp.Reserve(Config.NumCodeGroups + 1);
                // JIT the kernels now (~0.3 s), not on the first sentence's prefill
                var warm = new float[4 * _h];
                _talker.Reserve(8); _talker.Run(warm, 4); _talker.Run(warm.AsSpan(0, _h), 1); _talker.Reset();
                _nativeCp.Run(warm, 2, 0); _nativeCp.Run(warm.AsSpan(0, _h), 1, 1); _nativeCp.Reset();
                _cpFactory = () => throw new InvalidOperationException("no ONNX code predictor in a native model folder");
            }
            else
            {
            // CUDA: the talker's single-token step is captured too (one graph per KV bucket, see LmRunner.Fit)
            bool talkerGraph = backend == ExecutionBackend.Cuda && o.Backend.CudaGraph;
            using (var so = OrtBackends.Create(backend, o.Backend, threads: lmThreads, cudaGraph: talkerGraph))
            {
                var mem = OrtBackends.Device(backend, o.Backend);
                // CUDA: talker_explicit.onnx (explicit_talker.py) replaces GroupQueryAttention, whose Turing decode
                // kernel has little parallelism over the keys, with RotaryEmbedding + ScatterND + split-K MatMuls.
                var talkerFile = Environment.GetEnvironmentVariable("Q3_TALKER")
                    ?? (backend == ExecutionBackend.Cuda && File.Exists(Path.Combine(dir, "talker_explicit.onnx")) ? "talker_explicit.onnx" : "talker.onnx");
                var talker = new LmRunner(Path.Combine(dir, talkerFile), so, Config.Talker, _h, mem, cudaGraph: talkerGraph);
                _talker = talker;
                // CUDA MatMulNBits is fast up to 4 rows only: long prompts run as captured 4-row steps (LmRunner.MaxRowsPerRun)
                if (backend == ExecutionBackend.Cuda)
                    talker.MaxRowsPerRun = int.TryParse(Environment.GetEnvironmentVariable("Q3_ROWS"), out var rowsPerRun) ? rowsPerRun : 4;
                if (backend == ExecutionBackend.Cuda && talker.KvType == Microsoft.ML.OnnxRuntime.Tensors.TensorElementType.Float)
                {
                    // ORT's CUDA GroupQueryAttention has fp16/bf16 kernels only: an fp32 graph falls back to CPU
                    // attention with host<->device copies, which breaks the in-place KV cache.
                    talker.Dispose();
                    throw new NotSupportedException($"'{Path.GetFileName(dir)}' has an fp32 KV cache, which the CUDA EP cannot run " +
                        "(GroupQueryAttention on CUDA is fp16-only). Use fp16 or int4-fp16 on CUDA.");
                }
            }
            // The code predictor runs 15 tiny steps per frame and is bound by kernel launches; its KV capacity is
            // fixed (16), so on CUDA its steps are captured once as CUDA graphs and replayed. WebGPU graph capture
            // (plugin EP 0.6) runs 2x faster in the bench but generates wrong codes from the first frame, so it stays off.
            bool graph = backend == ExecutionBackend.Cuda && o.Backend.CudaGraph;
            var backendOptions = o.Backend;
            _cpFactory = () =>
            {
                using var so = OrtBackends.Create(backend, backendOptions, threads: lmThreads, cudaGraph: graph);
                var cp = new LmRunner(Path.Combine(dir, "code_predictor.onnx"), so, Config.CodePredictor, _h,
                                      OrtBackends.Device(backend, backendOptions), cudaGraph: graph);
                cp.Reserve(Config.NumCodeGroups + 1);
                if (cp.HasHeadWeightInput) _heads = LoadHeads(dir, cp.KvType);
                return cp;
            };
            // One Run per frame instead of 15 (and no host round trip per codebook): see CpFrameRunner.
            // CUDA: cp_frame_explicit.onnx (build_cp_frame.py --attn explicit) replaces GroupQueryAttention, whose decode
            // path costs ~44 us per call on Turing, with MatMul/Softmax over in-graph KV and constant RoPE matrices:
            // 15.0 -> 12.9 ms per frame on a GTX 1660 Ti, Parakeet gate within noise. On WebGPU GQA is faster (22 vs 35 ms).
            var explicitPath = Path.Combine(dir, "cp_frame_explicit.onnx");
            var framePath = Path.Combine(dir, Environment.GetEnvironmentVariable("Q3_FRAME")
                ?? (backend == ExecutionBackend.Cuda && File.Exists(explicitPath) ? "cp_frame_explicit.onnx" : "cp_frame.onnx"));
            // WebGPU: the static-KV build (one in-place cache per layer, see CpFrameRunner.BindStaticKv) is the one
            // WebGPU graph capture accepts; replaying the frame removes ~1700 kernel dispatches from the CPU side
            // (int8: 42 -> 22 ms/frame on a GTX 1660 Ti, codes identical to the CPU).
            var staticPath = Path.Combine(dir, "cp_frame_static.onnx");
            bool webGpuCapture = backend == ExecutionBackend.WebGpu && o.Backend.CudaGraph && File.Exists(staticPath);
            if (webGpuCapture) framePath = staticPath;
            if (o.UseFrameGraph && File.Exists(framePath))
            {
                // all shapes static: on CUDA the whole frame is captured once as a CUDA graph and replayed
                bool capture = (backend == ExecutionBackend.Cuda && o.Backend.CudaGraph) || webGpuCapture;
                using var so = OrtBackends.Create(backend, o.Backend, threads: lmThreads, cudaGraph: capture);
                _frame = new CpFrameRunner(framePath, so, _h, Config.NumCodeGroups - 1, OrtBackends.Device(backend, o.Backend), capture);
            }
            else _cp = _cpFactory();
            }
            // WebGPU EP 0.6 leaves the vocoder's ConvTranspose/Sin (SnakeBeta) on the CPU and the process fail-fasts at
            // the first WebGPU->CPU hand-off inside the graph, so with WebGPU the codec decoder runs on the CPU EP
            // unless asked otherwise (the LM, which is most of the work, stays on the GPU).
            var decBackend = decBackendEarly;
            _codecDir = o.CodecDir;
            _decoderOptions = OrtBackends.Create(decBackend, o.Backend, threads: decThreads, spin: false);
            _stream = new StreamingCodecDecoder(o.CodecDir, _decoderOptions, Config.NumCodeGroups, cpuOps: decBackend == ExecutionBackend.Cpu);   // Winograd vocoder: opt-in (Q3_WINO=1), no end-to-end gain

        }

        private OrtValue[] LoadHeads(string dir, TensorElementType type)
        {
            int v = Config.CodePredictor.VocabSize, n = Config.NumCodeGroups - 1;
            var file = Path.Combine(dir, type == TensorElementType.Float16 ? "cp_lm_heads.f16.bin" : "cp_lm_heads.f32.bin");
            var bytes = File.ReadAllBytes(file);
            int per = bytes.Length / n;
            var heads = new OrtValue[n];
            for (int i = 0; i < n; i++)
            {
                heads[i] = OrtValue.CreateAllocatedTensorValue(OrtAllocator.DefaultInstance, type, [_h, v]);
                var dst = heads[i].GetTensorMutableRawData();
                bytes.AsSpan(i * per, per).CopyTo(dst);
            }
            return heads;
        }

        /// <summary>Builds the talker prompt (same layout as Qwen3TTSForConditionalGeneration.generate).</summary>
        /// <summary>Codec id of the speaker slot when the speaker is a mixed vector instead of a table row.</summary>
        private const int MixedSpeaker = -1;
        /// <summary>Code of a codebook that was not generated (the decoder's zero row, see <see cref="TtsRequest.Codebooks"/>).</summary>
        internal const int DroppedCode = 2048;
        private float[]?[]? _cpMean;

        /// <summary>Mean embedding of residual codebook <paramref name="group"/> (1..15), computed once.</summary>
        private ReadOnlySpan<float> CpCodecMean(int group)
        {
            _cpMean ??= new float[]?[Config.NumCodeGroups];
            if (_cpMean[group] is { } m) return m;
            int v = Config.CodePredictor.VocabSize;
            var sum = new float[_h];
            for (int t = 0; t < v; t++) System.Numerics.Tensors.TensorPrimitives.Add(sum, _emb.CpCodec(group, t), sum);
            System.Numerics.Tensors.TensorPrimitives.Multiply(sum, 1f / v, sum);
            return (_cpMean[group] = sum);
        }

        /// <summary>
        /// Built-in speaker → its codec id. Named voice or inline mix → <see cref="MixedSpeaker"/> and the mixed row
        /// (<see cref="Onnx.Voices.Build"/>); its dominant speaker decides the Chinese dialect.
        /// </summary>
        private (int Id, float[]? Vector, string DialectSpeaker, string Key) ResolveVoice(string speaker)
        {
            var name = speaker.Trim().ToLowerInvariant();
            if (Config.Speakers.TryGetValue(name, out int id)) return (id, null, name, "");
            IReadOnlyList<(string Speaker, float Weight)> mix =
                NamedVoices.TryGetValue(name, out var v) ? v.Mix
                : Onnx.Voices.IsInlineMix(name) ? Onnx.Voices.ParseMix(name)
                : throw new ArgumentException($"Unknown speaker '{speaker}'. Built-in: {string.Join(", ", Config.Speakers.Keys)}" +
                                              (NamedVoices.Count > 0 ? $"; voices: {string.Join(", ", NamedVoices.Keys)}" : "") +
                                              "; or a mix such as serena:0.6+vivian:0.4");
            if (mix.Count == 1 && mix[0].Weight == 1f && Config.Speakers.TryGetValue(mix[0].Speaker, out id)) return (id, null, mix[0].Speaker, "");
            var vec = Onnx.Voices.Build(mix, Config, _emb.Codec, _h);
            var dominant = mix.MaxBy(m => m.Weight).Speaker;
            return (MixedSpeaker, vec, dominant, "|" + Onnx.Voices.Format(mix));
        }

        private (float[] Prefill, int Length, List<int> Trailing, int PrefixRows, string PrefixKey) BuildPrompt(TtsRequest r)
        {
            var ids = Tokenizer.Encode($"<|im_start|>assistant\n{Lexicon.Apply(r.Text)}<|im_end|>\n<|im_start|>assistant\n");
            if (ids.Count < 9) throw new ArgumentException("Text is empty.");
            var tok = Config.Tokens; var cd = Config.Codec;
            var (spk, spkVec, spkKey, voiceKey) = ResolveVoice(r.Speaker);
            var lang = r.Language.ToLowerInvariant();
            int? langId = lang == "auto" ? null
                : Config.Languages.TryGetValue(lang, out var l) ? l : throw new ArgumentException($"Unknown language '{r.Language}'.");
            if (lang is "chinese" or "auto" && Config.SpeakerDialect.TryGetValue(spkKey, out var dialect) && dialect is not null)
                langId = Config.Languages[dialect];
            var codecPre = langId is null
                ? new List<int> { cd["codec_nothink_id"], cd["codec_think_bos_id"], cd["codec_think_eos_id"] }
                : new List<int> { cd["codec_think_id"], cd["codec_think_bos_id"], langId.Value, cd["codec_think_eos_id"] };
            codecPre.Add(spk);
            codecPre.Add(cd["codec_pad_id"]);
            codecPre.Add(cd["codec_bos_id"]);

            int pad = tok["tts_pad_token_id"], bos = tok["tts_bos_token_id"], eos = tok["tts_eos_token_id"];
            var text = ids.GetRange(3, ids.Count - 8);           // strip "<|im_start|>assistant\n" and "<|im_end|>\n<|im_start|>assistant\n"
            var rows = new List<(int? Text, int? Codec)>();
            // style instruction (qwen-tts: "<|im_start|>user\n{instruct}<|im_end|>\n" text rows first; the reference drops it
            // for the 0.6B model, which was not trained to follow it: experimental)
            var instructIds = string.IsNullOrWhiteSpace(r.Instruct) ? [] : Tokenizer.Encode($"<|im_start|>user\n{r.Instruct.Trim()}<|im_end|>\n");
            foreach (var t in instructIds) rows.Add((t, null));
            for (int i = 0; i < 3; i++) rows.Add((ids[i], null));                      // role
            for (int i = 0; i < codecPre.Count - 2; i++) rows.Add((pad, codecPre[i]));  // tts_pad * n + codec tags
            rows.Add((bos, codecPre[^2]));                                             // tts_bos + codec_pad
            // everything so far depends only on the language and speaker tags: its KV can be cached (LmRunner.SavePrefix)
            int prefixRows = rows.Count;
            string prefixKey = string.Join(',', instructIds.Concat(ids.Take(3)).Concat(codecPre)) + voiceKey;
            var trailing = new List<int>();
            if (r.StreamingText)
            {
                rows.Add((text[0], codecPre[^1]));                                     // first text token + codec_bos
                trailing.AddRange(text.Skip(1));
                trailing.Add(eos);
            }
            else
            {
                foreach (var t in text) rows.Add((t, cd["codec_pad_id"]));
                rows.Add((eos, cd["codec_pad_id"]));
                rows.Add((pad, cd["codec_bos_id"]));
            }
            var buf = new float[rows.Count * _h];
            for (int i = 0; i < rows.Count; i++)
            {
                var dst = buf.AsSpan(i * _h, _h);
                if (rows[i].Text is { } t) _emb.Text(t, dst);
                if (rows[i].Codec is { } c)
                    System.Numerics.Tensors.TensorPrimitives.Add(dst, c == MixedSpeaker ? spkVec! : _emb.Codec(c), dst);
            }
            return (buf, rows.Count, trailing, prefixRows, prefixKey);
        }

        public async IAsyncEnumerable<AudioChunk> StreamAsync(TtsRequest r, StreamingOptions so, SynthesisStats stats,
            [EnumeratorCancellation] CancellationToken ct)
        {
            stats.Backend = Backend.ToString();
            stats.Precision = Config.Precision;
            var clock = Stopwatch.StartNew();
            var frames = Channel.CreateUnbounded<int[]>(new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });
            var audio = Channel.CreateUnbounded<AudioChunk>(new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });
            using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);

            var gen = OnWorker(() =>
            {
                try { Generate(r, stats, clock, f => frames.Writer.TryWrite(f), cts.Token); frames.Writer.TryComplete(); }
                catch (Exception ex) { frames.Writer.TryComplete(ex); }
            });

            var dec = Task.Factory.StartNew(async () =>
            {
                try { await DecodeLoop(frames.Reader, audio.Writer, so, stats, clock, cts.Token); audio.Writer.TryComplete(); }
                catch (Exception ex) { audio.Writer.TryComplete(ex); }
            }, cts.Token, TaskCreationOptions.LongRunning, TaskScheduler.Default).Unwrap();

            try
            {
                await foreach (var c in audio.Reader.ReadAllAsync(ct).ConfigureAwait(false))
                    yield return c;
            }
            finally
            {
                cts.Cancel();
                try { await Task.WhenAll(gen, dec).ConfigureAwait(false); } catch (OperationCanceledException) { }
            }
            await gen; await dec;   // surface exceptions
            stats.TotalMs = clock.Elapsed.TotalMilliseconds;
        }

        private async Task DecodeLoop(ChannelReader<int[]> reader, ChannelWriter<AudioChunk> writer, StreamingOptions so,
            SynthesisStats stats, Stopwatch clock, CancellationToken ct)
        {
            var list = new List<int[]>();
            int decoded = 0, index = 0;
            _stream.Reset();
            long sample = 0;
            void Emit(int end, bool last)
            {
                var t0 = clock.Elapsed.TotalMilliseconds;
                var pcm = end > decoded ? _stream.Decode(list, decoded, end) : [];
                stats.DecoderMs += clock.Elapsed.TotalMilliseconds - t0;
                decoded = end;
                var now = clock.Elapsed.TotalMilliseconds;
                if (index == 0 && pcm.Length > 0) stats.FirstAudioMs = now;
                writer.TryWrite(new AudioChunk(pcm, index++, sample, now, last));
                stats.Chunks = index;
                sample += pcm.Length;
            }
            while (await reader.WaitToReadAsync(ct).ConfigureAwait(false))
            {
                while (reader.TryRead(out var f)) list.Add(f);
                int need = decoded == 0 ? so.FirstChunkFrames : so.ChunkFrames;
                // when the generator is ahead (fast GPU), decode everything that is ready in one call
                if (list.Count - decoded >= need) Emit(Math.Min(list.Count, decoded + Math.Max(need, so.MaxChunkFrames)), false);
            }
            Emit(list.Count, true);
        }

        private void Generate(TtsRequest r, SynthesisStats stats, Stopwatch clock, Action<int[]> emit, CancellationToken ct)
        {
            var (prefill, len, trailing, prefixRows, prefixKey) = BuildPrompt(r);
            stats.PromptTokens = len;
            int G = Config.NumCodeGroups, eos = Config.CodecEos, pad = Config.Tokens["tts_pad_token_id"];
            var sampler = new Sampler(r.Sampling);
            // a growable cache starts small and follows the live length (GPU attention cost grows with the buffer size)
            if (_talker.CanGrow) _talker.Fit(len + 128);
            else { _talker.Reserve(len + r.MaxFrames + 1); _talker.Reset(); }
            var t0 = clock.Elapsed.TotalMilliseconds;
            if (_talker is LmRunner { CanCachePrefix: true } lr && Environment.GetEnvironmentVariable("Q3_PREFIX") != "0")
            {
                // constant prefix from the device cache, then the rest (one row when streaming text: a captured step)
                if (!lr.RestorePrefix(prefixKey)) { lr.Run(prefill.AsSpan(0, prefixRows * _h), prefixRows); lr.SavePrefix(prefixKey); }
                lr.Run(prefill.AsSpan(prefixRows * _h), len - prefixRows);
            }
            else _talker.Run(prefill, len);
            stats.PrefillMs = clock.Elapsed.TotalMilliseconds - t0;
            stats.TalkerMs += stats.PrefillMs;

            var history = new HashSet<int>();
            int kept = Math.Clamp(r.Codebooks ?? (int.TryParse(Environment.GetEnvironmentVariable("Q3_CB"), out var cb) ? cb : G), 2, G);
            // the talker was trained on the sum of all 16 embeddings: a dropped codebook adds the mean of its table (the
            // expected value of an unknown code); Q3_CB_FILL=zero adds nothing, which slows the speech more and raises CER
            bool fillMean = Environment.GetEnvironmentVariable("Q3_CB_FILL") != "zero";
            var cpIn = new float[2 * _h];
            var rand = new float[G - 1];
            var x = new float[_h];
            for (int step = 0; step < r.MaxFrames; step++)
            {
                ct.ThrowIfCancellationRequested();
                int c0 = sampler.SampleTalker(_talker.Logits, history, step, eos);
                if (c0 == eos) break;
                history.Add(c0);
                var codes = new int[G];
                codes[0] = c0;

                var tp = clock.Elapsed.TotalMilliseconds;
                _talker.Hidden.CopyTo(cpIn);
                _emb.Codec(c0).CopyTo(cpIn.AsSpan(_h));
                bool frame = _frame is not null && sampler.SubtalkerFitsFrameGraph(FrameTopK);
                if (frame)
                {
                    sampler.SubtalkerUniforms(rand);
                    _frame!.Run(cpIn, rand, sampler.SubtalkerInverseTemperature, codes.AsSpan(1));
                }
                else if (_nativeCp is { } ncp)
                {
                    // native CPU engine: 15 steps without ONNX Runtime, sampled on the host as the per-step graph does
                    ncp.Reset();
                    ncp.Run(cpIn, 2, 0);
                    codes[1] = sampler.SampleSubtalker(ncp.Logits);
                    for (int j = 1; j < kept - 1; j++)
                    {
                        ncp.Run(_emb.CpCodec(j, codes[j]), 1, j);
                        codes[j + 1] = sampler.SampleSubtalker(ncp.Logits);
                    }
                }
                else
                {
                    var cp = _cp ??= _cpFactory();
                    cp.Reset();
                    cp.Run(cpIn, 2, 0, _heads.Length > 0 ? _heads[0] : null);
                    codes[1] = sampler.SampleSubtalker(cp.Logits);
                    for (int j = 1; j < kept - 1; j++)
                    {
                        cp.Run(_emb.CpCodec(j, codes[j]), 1, j, _heads.Length > 0 ? _heads[j] : null);
                        codes[j + 1] = sampler.SampleSubtalker(cp.Logits);
                    }
                }
                if (!frame) for (int j = Math.Max(kept, 1); j < G; j++) codes[j] = DroppedCode;
                stats.PredictorMs += clock.Elapsed.TotalMilliseconds - tp;

                stats.Codes.Add(codes);
                stats.Frames = stats.Codes.Count;
                stats.AudioSeconds = stats.Frames * (double)Config.SamplesPerFrame / Config.SampleRate;
                if (step == 0) stats.FirstFrameMs = clock.Elapsed.TotalMilliseconds;
                emit(codes);

                // next talker input: sum of all 16 codebook embeddings + next text token (or tts_pad)
                _emb.Codec(c0).CopyTo(x);
                if (frame) System.Numerics.Tensors.TensorPrimitives.Add(x, _frame!.EmbedSum, x);
                else
                    for (int j = 1; j < G; j++)
                        if (codes[j] != DroppedCode) System.Numerics.Tensors.TensorPrimitives.Add(x, _emb.CpCodec(j, codes[j]), x);
                        else if (fillMean) System.Numerics.Tensors.TensorPrimitives.Add(x, CpCodecMean(j), x);
                _emb.Text(step < trailing.Count ? trailing[step] : pad, x, add: true);
                var tt = clock.Elapsed.TotalMilliseconds;
                if (_talker.Length + 1 > _talker.Capacity) _talker.Grow(_talker.Length + 1);
                _talker.Run(x, 1);
                stats.TalkerMs += clock.Elapsed.TotalMilliseconds - tt;
                if (step == r.MaxFrames - 1) stats.HitMaxFrames = true;
            }
        }

        public void Dispose()
        {
            _work.CompleteAdding();
            _worker?.Join();
            _work.Dispose();
            _talker.Dispose(); _cp?.Dispose(); _nativeCp?.Dispose(); _pool?.Dispose(); _frame?.Dispose(); _stream.Dispose(); _oneShot?.Dispose(); _decoderOptions.Dispose();
            foreach (var h in _heads) h.Dispose();
            _emb.Dispose();
        }
    }
}
