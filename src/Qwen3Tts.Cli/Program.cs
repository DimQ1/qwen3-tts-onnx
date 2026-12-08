using System.Diagnostics;
using System.Text;
using Qwen3Tts.Cli;
using Qwen3Tts.Onnx;
using Qwen3Tts.Onnx.Audio;

Console.OutputEncoding = Encoding.UTF8;
Console.InputEncoding = Encoding.UTF8;

var cli = CliArgs.Parse(args);
var root = FindRepoRoot();
var engineOptions = new EngineOptions
{
    ModelRoot = cli.Get("models") ?? Path.Combine(root, "models", "qwen3-tts-0.6b-cv"),
    CodecDir = cli.Get("codec") ?? Path.Combine(root, "models", "codec-12hz"),
    Backend = new BackendOptions
    {
        CpuThreads = int.Parse(cli.Get("threads") ?? "0"),
        DecoderThreads = int.Parse(cli.Get("decoder-threads") ?? "0"),
        CudnnBinDir = cli.Get("cudnn"),
        CudaBinDir = cli.Get("cuda-bin"),
        WebGpuAdapter = cli.Get("adapter"),
        EnableProfiling = cli.Has("profile"),
        CudaGraph = !cli.Has("no-cuda-graph"),
        LogLevel = (Microsoft.ML.OnnxRuntime.OrtLoggingLevel)int.Parse(cli.Get("ort-log") ?? "2"),
    },
    Streaming = new StreamingOptions
    {
        FirstChunkFrames = int.Parse(cli.Get("first-chunk") ?? "2"),
        ChunkFrames = int.Parse(cli.Get("chunk") ?? "8"),
        MaxChunkFrames = int.Parse(cli.Get("max-chunk") ?? "24"),
    },
};
if (cli.Get("decoder-backend") is { } db) engineOptions.DecoderBackend = ParseBackend(db);
engineOptions.UseFrameGraph = !cli.Has("no-frame-graph");
AddPairs(cli.Get("ep-opt"), engineOptions.Backend.EpOptions);
AddPairs(cli.Get("session-config"), engineOptions.Backend.SessionConfig);

static void AddPairs(string? list, Dictionary<string, string> into)
{
    if (string.IsNullOrWhiteSpace(list)) return;
    foreach (var pair in list.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
    {
        var eq = pair.IndexOf('=');
        if (eq <= 0) throw new ArgumentException($"expected key=value, got '{pair}'");
        into[pair[..eq]] = pair[(eq + 1)..];
    }
}

try
{
    switch (cli.Command)
    {
        case "devices": Devices(); break;
        case "say": await Say(); break;
        case "chat": await Interactive(); break;
        case "test": await new TestSuite(engineOptions, cli, root).RunAsync(); break;
        case "asr-set": await new AsrSet(engineOptions, cli, root).RunAsync(); break;
        case "decoder-check":
            Console.WriteLine(Bench.DecoderFusedSnr(engineOptions.CodecDir, engineOptions.Backend));
            break;
        case "bench-decoder":
            foreach (var t in (cli.Get("threads-list") ?? "3,6").Split(',').Select(int.Parse))
                foreach (var ch in (cli.Get("chunks") ?? "8,16,24").Split(',').Select(int.Parse))
                    Console.WriteLine(Bench.Decoder(engineOptions.CodecDir, ParseBackend(cli.Get("backend") ?? "cpu"), engineOptions.Backend, t, ch));
            break;
        case "bench":
            var benchBackend = ParseBackend(cli.Get("backend") ?? "cuda");
            foreach (var cap in (cli.Get("capacity") ?? "0").Split(',').Select(int.Parse))
                foreach (var g in cli.Has("talker-graph") ? new[] { false, true } : [false])
                    Console.WriteLine(Bench.Talker(Path.Combine(engineOptions.ModelRoot, cli.Get("precision") ?? "fp16"), benchBackend, engineOptions.Backend,
                                                   int.Parse(cli.Get("steps") ?? "40"), cap, g));
            if (cli.Has("talker-only")) break;
            foreach (var g in benchBackend != ExecutionBackend.Cpu ? new[] { false, true } : [false])
                foreach (var line in Bench.CodePredictor(Path.Combine(engineOptions.ModelRoot, cli.Get("precision") ?? "fp16"),
                             ParseBackend(cli.Get("backend") ?? "cuda"), engineOptions.Backend, g))
                    Console.WriteLine(line);
            break;
        case "prefix-check":
            foreach (var line in Diagnostics.PrefixCheck(Path.Combine(engineOptions.ModelRoot, cli.Get("precision") ?? "int8-fp16"), ParseBackend(cli.Get("backend") ?? "cuda"),
                         engineOptions.Backend, cli.Has("graph"), int.Parse(cli.Get("rows") ?? "20"), int.Parse(cli.Get("prefix") ?? "9"), int.Parse(cli.Get("max-rows") ?? "4")))
                Console.WriteLine(line);
            break;
        case "bench-graph":
            foreach (var f in cli.Get("model")!.Split(','))
                foreach (var g in cli.Has("graph") ? new[] { false, true } : [false])
                    foreach (var cap in (cli.Get("capacity") ?? "64").Split(',').Select(int.Parse))
                        Console.WriteLine(Bench.Graph(f, ParseBackend(cli.Get("backend") ?? "cuda"), engineOptions.Backend, g,
                                                      int.Parse(cli.Get("runs") ?? "200"), cap, Math.Min(cap - 1, int.Parse(cli.Get("past") ?? "16"))));
            break;
        case "bench-frame":
            Console.WriteLine(FrameDiagnostics.Bench(Path.Combine(engineOptions.ModelRoot, cli.Get("precision") ?? "fp32"), ParseBackend(cli.Get("backend") ?? "cpu"), engineOptions.Backend, cli.Has("graph")));
            break;
        case "compare-frame":
            foreach (var line in FrameDiagnostics.Compare(Path.Combine(engineOptions.ModelRoot, cli.Get("precision") ?? "fp16"),
                         ParseBackend(cli.Get("a") ?? "cpu"), ParseBackend(cli.Get("b") ?? "cuda"), engineOptions.Backend, int.Parse(cli.Get("frames") ?? "4"), cli.Has("graph")))
                Console.WriteLine(line);
            break;
        case "compare":
            foreach (var line in Diagnostics.CompareBackends(Path.Combine(engineOptions.ModelRoot, cli.Get("precision") ?? "fp32"),
                         ParseBackend(cli.Get("a") ?? "cpu"), ParseBackend(cli.Get("b") ?? "cuda"), engineOptions.Backend,
                         int.Parse(cli.Get("steps") ?? "6"), int.Parse(cli.Get("capacity") ?? "64"), int.Parse(cli.Get("reset") ?? "0"), float.Parse(cli.Get("amp") ?? "0.1", System.Globalization.CultureInfo.InvariantCulture), cli.Has("fixed-total"), cli.Has("graph")))
                Console.WriteLine(line);
            break;
        case "kernel-ab":
            foreach (var t in (cli.Get("threads-list") ?? "4").Split(',').Select(int.Parse))
                foreach (var line in Qwen3Tts.Onnx.Native.NativeDiagnostics.KernelAb(t, int.Parse(cli.Get("rounds") ?? "5")))
                    Console.WriteLine(line);
            break;
        case "quad-check":
            foreach (var b in new[] { 6, 5, 4 })
                foreach (var blk in new[] { 32, 16 })
                    foreach (var line in Qwen3Tts.Onnx.Native.NativeDiagnostics.QuadCheck(b, 1024, 256, blk)) Console.WriteLine(line);
            break;
        case "native-check":
            foreach (var line in Qwen3Tts.Onnx.Native.NativeDiagnostics.Compare(cli.Get("ref") ?? Path.Combine(root, "models", "exp", "q8ref"),
                         Path.Combine(engineOptions.ModelRoot, cli.Get("precision") ?? "q8"), engineOptions.Backend, int.Parse(cli.Get("threads") ?? "4")))
                Console.WriteLine(line);
            break;
        case "native-kernel":
            foreach (var t in (cli.Get("threads-list") ?? "1,2,4,6").Split(',').Select(int.Parse))
                foreach (var line in Qwen3Tts.Onnx.Native.NativeDiagnostics.Kernel(t, int.Parse(cli.Get("block") ?? "32"), long.Parse(cli.Get("volume") ?? "2000000000"), int.Parse(cli.Get("bits") ?? "8")))
                    Console.WriteLine(line);
            break;
        case "native-bench":
            foreach (var t in (cli.Get("threads-list") ?? "4").Split(',').Select(int.Parse))
                foreach (var line in Qwen3Tts.Onnx.Native.NativeDiagnostics.Bench(Path.Combine(engineOptions.ModelRoot, cli.Get("precision") ?? "q8"), t))
                    Console.WriteLine(line);
            break;
        default: Help(); break;
    }
}
catch (Exception ex)
{
    Console.Error.WriteLine($"error: {ex.Message}");
    if (cli.Has("verbose")) Console.Error.WriteLine(ex);
    return 1;
}
return 0;

void Help()
{
    Console.WriteLine("""
    qwen3tts - Qwen3-TTS 12Hz streaming synthesis on ONNX Runtime (CPU / CUDA / WebGPU)

      qwen3tts devices
      qwen3tts say "text" [--lang russian|english|auto] [--speaker ryan] [--backend cpu|cuda|webgpu]
                          [--precision q8|fp32|int8|int4|fp16|int8-fp16|int4-fp16] [--out file.wav] [--play] [--seed N] [--greedy]
                          [--instruct "style"] [--temperature 0.9] [--top-k 50]  talker sampling (code 0: what is said)
                          [--codebooks 2..16]  CPU: generate fewer codebooks (faster, lossy; 10-12 sound close to 16)
                          defaults: cpu q6 (native engine), cuda int8-fp16, webgpu int8 (fp32 is not supported on CUDA)
      qwen3tts chat [--backend ...]      interactive: type text to hear it streamed; commands:
                                         :cpu :cuda :webgpu  (switch backend at runtime)  :precision <p>
                                         :lang <l>  :speaker <s>  :play on|off  :stats  :quit
      qwen3tts test [--matrix "cpu:fp32,int8;cuda:int8-fp16"] [--out results]   RU/EN suite (parity, streaming, RTF)
      qwen3tts asr-set [--matrix "cpu:fp32,int8"] [--seeds 3] [--out dir]   RU/EN sentences x seeds as 16 kHz WAV+TXT for WerEval
      qwen3tts compare --precision fp16 --a cpu --b cuda [--steps N --capacity N --reset N]   logits parity of the LM graphs
      qwen3tts bench --backend cuda --precision int8-fp16                     code predictor ms/frame

    common: --models <dir> --codec <dir> --threads N --first-chunk 2 --chunk 8 --max-chunk 24 --decoder-backend <b>
            --cudnn <dir with cudnn64_9.dll> --adapter <WebGPU adapter substring> --text-streaming
            --no-frame-graph (15 code-predictor Runs per frame instead of cp_frame.onnx)
            --no-cuda-graph --profile --ort-log 0..4 --verbose --dump-codes N
            --ep-opt k=v[,k=v]          extra CUDA/WebGPU provider options (e.g. enableMatmulFp32Accumulation=1)
            --session-config k=v[,k=v]  extra session config (e.g. session.kernel_dispatch_policy=latency)
    """);
}

void Devices()
{
    Console.WriteLine($"ONNX Runtime {Microsoft.ML.OnnxRuntime.OrtEnv.Instance().GetVersionString()}");
    Console.WriteLine("Providers: " + string.Join(", ", Microsoft.ML.OnnxRuntime.OrtEnv.Instance().GetAvailableProviders()));
    try { foreach (var d in OrtBackends.WebGpuDevices()) Console.WriteLine("  " + OrtBackends.DescribeDevice(d)); }
    catch (Exception ex) { Console.WriteLine($"  WebGPU EP: {ex.Message}"); }
    foreach (var b in new[] { ExecutionBackend.Cpu, ExecutionBackend.Cuda, ExecutionBackend.WebGpu })
    {
        try
        {
            using var so = OrtBackends.Create(b, engineOptions.Backend);
            Console.WriteLine($"  {b}: session options OK");
        }
        catch (Exception ex) { Console.WriteLine($"  {b}: {ex.Message}"); }
    }
}

TtsRequest MakeRequest(string text, string lang, string speaker) => new()
{
    Text = text,
    Language = lang,
    Speaker = speaker,
    StreamingText = cli.Has("text-streaming"),
    MaxFrames = int.Parse(cli.Get("max-frames") ?? "1500"),
    Instruct = cli.Get("instruct"),
    Codebooks = cli.Get("codebooks") is { } cb ? int.Parse(cb) : null,
    Sampling = cli.Has("greedy") ? SamplingOptions.Greedy
        : new SamplingOptions
        {
            Seed = cli.Get("seed") is { } s ? int.Parse(s) : null,
            Temperature = cli.Get("temperature") is { } tv ? float.Parse(tv, System.Globalization.CultureInfo.InvariantCulture) : 0.9f,
            TopK = cli.Get("top-k") is { } kv ? int.Parse(kv) : 50,
        },
};

async Task Say()
{
    var text = cli.Positional.FirstOrDefault() ?? throw new ArgumentException("text is required");
    var backend = ParseBackend(cli.Get("backend") ?? "cpu");
    var sw = Stopwatch.StartNew();
    using var engine = Qwen3TtsEngine.Create(engineOptions, backend, cli.Get("precision"));
    Console.WriteLine($"[{OrtBackends.Describe(engine.Backend)} / {engine.Precision}] loaded in {sw.ElapsedMilliseconds} ms");
    var req = MakeRequest(text, cli.Get("lang") ?? "auto", cli.Get("speaker") ?? "ryan");
    await SpeakAsync(engine, req, cli.Has("play"), cli.Get("out"));
}

async Task<SynthesisStats> SpeakAsync(Qwen3TtsEngine engine, TtsRequest req, bool play, string? outPath)
{
    var stats = new SynthesisStats();
    var all = new List<float>();
    using var player = play ? new WaveOutPlayer(24000) : null;
    await foreach (var chunk in engine.StreamAsync(req, stats))
    {
        player?.Enqueue(chunk.Samples);
        all.AddRange(chunk.Samples);
        Console.Write($"\r  chunk #{chunk.Index,-3} +{chunk.Samples.Length / 24000.0,5:F2}s audio @ {chunk.ElapsedMs,7:F0} ms   ");
    }
    Console.WriteLine();
    Console.WriteLine($"  first audio {stats.FirstAudioMs:F0} ms | {stats.Frames} frames = {stats.AudioSeconds:F2}s audio in {stats.TotalMs:F0} ms " +
                      $"| RTF {stats.Rtf:F3} | prefill {stats.PrefillMs:F0} ms, talker {stats.TalkerMs:F0} ms, predictor {stats.PredictorMs:F0} ms, decoder {stats.DecoderMs:F0} ms");
    if (Environment.GetEnvironmentVariable("Q3_PROF") == "1") Console.WriteLine("  " + Qwen3Tts.Onnx.Native.NativeDiagnostics.TakeProfile());
    if (outPath is not null) { WavFile.Write(outPath, all.ToArray(), 24000); Console.WriteLine($"  saved {outPath}"); }
    if (cli.Has("dump-codes"))
        foreach (var f in stats.Codes.Take(int.Parse(cli.Get("dump-codes") ?? "20"))) Console.WriteLine("  " + string.Join(' ', f));
    player?.WaitUntilDone();
    return stats;
}

async Task Interactive()
{
    var backend = ParseBackend(cli.Get("backend") ?? "cpu");
    using var engine = Qwen3TtsEngine.Create(engineOptions, backend, cli.Get("precision"));
    string lang = cli.Get("lang") ?? "auto", speaker = cli.Get("speaker") ?? "ryan";
    bool play = !cli.Has("no-play");
    Console.WriteLine($"[{OrtBackends.Describe(engine.Backend)} / {engine.Precision}] ready ({engine.LastLoadMs:F0} ms). Type text, or :help");
    int n = 0;
    while (true)
    {
        Console.Write($"{engine.Backend.ToString().ToLowerInvariant()}/{engine.PrecisionFolder} {lang}/{speaker}> ");
        var line = Console.ReadLine();
        if (line is null) break;
        line = line.Trim();
        if (line.Length == 0) continue;
        if (line.StartsWith(':'))
        {
            var parts = line[1..].Split(' ', 2, StringSplitOptions.RemoveEmptyEntries);
            var arg = parts.Length > 1 ? parts[1] : "";
            try
            {
                switch (parts[0].ToLowerInvariant())
                {
                    case "quit" or "q" or "exit": return;
                    case "cpu" or "cuda" or "webgpu":
                        engine.SwitchBackend(ParseBackend(parts[0]), arg.Length > 0 ? arg : null);
                        Console.WriteLine($"  switched to {OrtBackends.Describe(engine.Backend)} / {engine.Precision} in {engine.LastLoadMs:F0} ms");
                        break;
                    case "precision":
                        engine.SwitchBackend(engine.Backend, arg);
                        Console.WriteLine($"  {engine.Precision} loaded in {engine.LastLoadMs:F0} ms");
                        break;
                    case "lang": lang = arg; break;
                    case "speaker": speaker = arg; break;
                    case "play": play = arg != "off"; break;
                    case "speakers":
                Console.WriteLine("  " + string.Join(", ", engine.Speakers));
                foreach (var v in engine.Voices)
                    Console.WriteLine($"  {v.Name} = {Voices.Format(v.Mix)}{(v.Description is null ? "" : "  # " + v.Description)}");
                break;
                    case "langs": Console.WriteLine("  " + string.Join(", ", engine.Languages)); break;
                    default: Console.WriteLine("  :cpu|:cuda|:webgpu [precision]  :precision <p>  :lang <l>  :speaker <s>  :speakers  :langs  :play on|off  :quit"); break;
                }
            }
            catch (Exception ex) { Console.WriteLine($"  error: {ex.Message}"); }
            continue;
        }
        try
        {
            var outDir = Path.Combine(root, "results", "chat");
            await SpeakAsync(engine, MakeRequest(line, lang, speaker), play, Path.Combine(outDir, $"utt{++n:D3}.wav"));
        }
        catch (Exception ex) { Console.WriteLine($"  error: {ex.Message}"); }
    }
}

static ExecutionBackend ParseBackend(string s) => s.ToLowerInvariant() switch
{
    "cpu" => ExecutionBackend.Cpu,
    "cuda" or "gpu" => ExecutionBackend.Cuda,
    "webgpu" or "wgpu" => ExecutionBackend.WebGpu,
    _ => throw new ArgumentException($"unknown backend '{s}'"),
};

static string FindRepoRoot()
{
    var d = new DirectoryInfo(AppContext.BaseDirectory);
    while (d is not null && !Directory.Exists(Path.Combine(d.FullName, "models"))) d = d.Parent;
    return d?.FullName ?? Directory.GetCurrentDirectory();
}

namespace Qwen3Tts.Cli
{
    internal sealed class CliArgs
    {
        public string Command { get; private init; } = "help";
        public List<string> Positional { get; } = [];
        private readonly Dictionary<string, string?> _opts = new(StringComparer.OrdinalIgnoreCase);

        public static CliArgs Parse(string[] args)
        {
            var a = new CliArgs { Command = args.Length > 0 ? args[0].ToLowerInvariant() : "help" };
            for (int i = 1; i < args.Length; i++)
            {
                if (args[i].StartsWith("--"))
                {
                    var key = args[i][2..];
                    string? val = i + 1 < args.Length && !args[i + 1].StartsWith("--") ? args[++i] : null;
                    a._opts[key] = val;
                }
                else a.Positional.Add(args[i]);
            }
            return a;
        }

        public string? Get(string key) => _opts.TryGetValue(key, out var v) ? v : null;
        public bool Has(string key) => _opts.ContainsKey(key);
    }
}
