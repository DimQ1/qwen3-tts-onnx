using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using Qwen3Tts.Onnx;
using Qwen3Tts.Onnx.Audio;

namespace Qwen3Tts.Cli;

/// <summary>
/// Russian / English test suite:
///  1. tokenizer parity with the HF tokenizer (prompt ids from the PyTorch reference run),
///  2. greedy code parity with PyTorch (exact match expected for fp32),
///  3. streaming synthesis with sampling: time to first audio, RTF, chunking; WAVs are saved,
///  4. streaming vs one-shot decode of the same codes (chunked causal decoding must reproduce the waveform),
///  5. runtime backend switching inside one process.
/// Results go to results/&lt;timestamp&gt;/report.json + report.md (+ WAV files) for the ASR check in tools/eval.
/// </summary>
internal sealed class TestSuite(EngineOptions options, CliArgs cli, string root)
{
    private sealed record Case(string Id, string Language, string Text, string? Reference);

    private static readonly Case[] Cases =
    [
        new("en_short", "english", "Hello! This is a streaming speech synthesis test running on ONNX Runtime.", "ref_en_full.json"),
        new("ru_short", "russian", "Привет! Это тест потокового синтеза речи на ONNX Runtime.", "ref_ru_full.json"),
        new("en_long", "english", "The quick brown fox jumps over the lazy dog. Streaming synthesis lets the listener hear the first words while the rest of the sentence is still being generated.", null),
        new("ru_long", "russian", "Съешь же ещё этих мягких французских булок, да выпей чаю. Потоковый синтез позволяет услышать первые слова, пока остальная часть фразы ещё генерируется.", null),
    ];

    private readonly List<Dictionary<string, object?>> _rows = [];
    private readonly List<string> _failures = [];
    private string _outDir = "";

    public async Task RunAsync()
    {
        var stamp = DateTime.Now.ToString("yyyyMMdd-HHmmss", CultureInfo.InvariantCulture);
        _outDir = Path.Combine(cli.Get("out") ?? Path.Combine(root, "results"), stamp);
        Directory.CreateDirectory(_outDir);
        var refDir = Path.Combine(root, "results", "reference");
        var matrix = ParseMatrix(cli.Get("matrix") ?? "cpu:fp32,int8,int8-fast;cuda:fp16,int8-fp16,int4-fp16;webgpu:fp32,int8,fp16");
        var speaker = cli.Get("speaker") ?? "ryan";
        int repeats = int.Parse(cli.Get("repeats") ?? "1");
        Log($"ONNX Runtime {Microsoft.ML.OnnxRuntime.OrtEnv.Instance().GetVersionString()}, output: {_outDir}");

        Qwen3TtsEngine? engine = null;
        try
        {
            foreach (var (backend, precisions) in matrix)
                foreach (var precision in precisions)
                {
                    var tag = $"{backend.ToString().ToLowerInvariant()}-{precision}";
                    try
                    {
                        if (engine is null) engine = Qwen3TtsEngine.Create(options, backend, precision);
                        else engine.SwitchBackend(backend, precision);     // runtime switch, same process
                    }
                    catch (Exception ex)
                    {
                        Fail($"{tag}: load failed: {ex.Message}");
                        continue;
                    }
                    Log($"== {tag}: {OrtBackends.Describe(engine.Backend)} / {engine.Precision}, sessions built in {engine.LastLoadMs:F0} ms");
                    await RunBackend(engine, tag, refDir, speaker, repeats);
                }
            if (engine is not null) await SwitchTest(engine, matrix);
        }
        finally { engine?.Dispose(); }

        WriteReports();
        Log(_failures.Count == 0 ? "ALL CHECKS PASSED" : $"{_failures.Count} FAILURE(S):\n  " + string.Join("\n  ", _failures));
    }

    private async Task RunBackend(Qwen3TtsEngine engine, string tag, string refDir, string speaker, int repeats)
    {
        // warm-up (first run pays for kernel selection / shader compilation / arena growth)
        var warm = await engine.SynthesizeAsync(new TtsRequest { Text = "Warm up.", Language = "english", Speaker = speaker, MaxFrames = 30 });
        Log($"   warm-up: {warm.Stats.TotalMs:F0} ms");

        foreach (var c in Cases)
        {
            var row = new Dictionary<string, object?> { ["config"] = tag, ["backend"] = engine.Backend.ToString(), ["precision"] = engine.PrecisionFolder, ["case"] = c.Id, ["language"] = c.Language, ["text"] = c.Text };

            // 1+2. tokenizer and greedy parity against the PyTorch reference
            if (c.Reference is not null && File.Exists(Path.Combine(refDir, c.Reference)))
            {
                using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(refDir, c.Reference)));
                var refIds = doc.RootElement.GetProperty("input_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
                var ids = engine.Tokenize($"<|im_start|>assistant\n{c.Text}<|im_end|>\n<|im_start|>assistant\n").ToArray();
                bool tokOk = ids.SequenceEqual(refIds);
                row["tokenizer_parity"] = tokOk;
                if (!tokOk) Fail($"{tag}/{c.Id}: tokenizer mismatch");

                var refCodes = doc.RootElement.GetProperty("codes").EnumerateArray().Select(f => f.EnumerateArray().Select(x => x.GetInt32()).ToArray()).ToList();
                var (gAudio, gStats) = await engine.SynthesizeAsync(new TtsRequest
                {
                    Text = c.Text, Language = c.Language, Speaker = doc.RootElement.GetProperty("speaker").GetString()!,
                    Sampling = SamplingOptions.Greedy, MaxFrames = refCodes.Count + 50,
                });
                int n = Math.Min(refCodes.Count, gStats.Codes.Count);
                int equalTokens = 0, firstDiff = -1;
                for (int i = 0; i < n; i++)
                {
                    int eq = refCodes[i].Zip(gStats.Codes[i]).Count(p => p.First == p.Second);
                    equalTokens += eq;
                    if (eq != 16 && firstDiff < 0) firstDiff = i;
                }
                double match = (double)equalTokens / (Math.Max(refCodes.Count, gStats.Codes.Count) * 16);
                bool exact = firstDiff < 0 && refCodes.Count == gStats.Codes.Count;
                row["greedy_ref_frames"] = refCodes.Count;
                row["greedy_frames"] = gStats.Codes.Count;
                row["greedy_token_match"] = Math.Round(match, 4);
                row["greedy_exact"] = exact;
                row["greedy_first_diff_frame"] = firstDiff;
                WavFile.Write(Path.Combine(_outDir, tag, $"{c.Id}_greedy.wav"), gAudio, 24000);
                if (engine.PrecisionFolder == "fp32" && engine.Backend == ExecutionBackend.Cpu && !exact)
                    Fail($"{tag}/{c.Id}: fp32 greedy codes differ from PyTorch (first diff frame {firstDiff})");
                Log($"   {c.Id,-9} greedy parity: {(exact ? "EXACT" : $"match {match:P1}, first diff @ {firstDiff}")} ({gStats.Codes.Count}/{refCodes.Count} frames)");
            }

            // 3. streaming synthesis with sampling (seeded), timing
            var runs = new List<SynthesisStats>();
            float[] audio = [];
            List<double> chunkTimes = [];
            for (int rep = 0; rep < repeats; rep++)
            {
                var stats = new SynthesisStats();
                var all = new List<float>();
                chunkTimes = [];
                await foreach (var ch in engine.StreamAsync(new TtsRequest { Text = c.Text, Language = c.Language, Speaker = speaker, Sampling = new SamplingOptions { Seed = 1234 + rep } }, stats))
                {
                    all.AddRange(ch.Samples);
                    chunkTimes.Add(ch.ElapsedMs);
                }
                runs.Add(stats);
                if (rep == 0) audio = all.ToArray();
                if (rep == 0)
                {
                    // 4. chunked streaming decode must equal a one-shot decode of the same codes
                    var full = engine.DecodeCodes(stats.Codes);
                    double maxDiff = 0;
                    int len = Math.Min(full.Length, audio.Length);
                    for (int i = 0; i < len; i++) maxDiff = Math.Max(maxDiff, Math.Abs(full[i] - audio[i]));
                    row["stream_vs_full_max_abs_diff"] = maxDiff;
                    row["stream_vs_full_length_equal"] = full.Length == audio.Length;
                    if (full.Length != audio.Length) Fail($"{tag}/{c.Id}: streamed length {audio.Length} != full {full.Length}");
                    WavFile.Write(Path.Combine(_outDir, tag, $"{c.Id}.wav"), audio, 24000);
                    row["codes"] = stats.Codes.Select(f => f.ToArray()).ToArray();
                }
            }
            var s0 = runs[0];
            row["frames"] = s0.Frames;
            row["audio_s"] = Math.Round(s0.AudioSeconds, 3);
            row["hit_max_frames"] = s0.HitMaxFrames;
            row["first_audio_ms"] = Math.Round(runs.Average(r => r.FirstAudioMs), 1);
            row["first_frame_ms"] = Math.Round(runs.Average(r => r.FirstFrameMs), 1);
            row["prefill_ms"] = Math.Round(runs.Average(r => r.PrefillMs), 1);
            row["total_ms"] = Math.Round(runs.Average(r => r.TotalMs), 1);
            row["rtf"] = Math.Round(runs.Average(r => r.Rtf), 4);
            row["talker_ms_per_frame"] = Math.Round(runs.Average(r => (r.TalkerMs - r.PrefillMs) / Math.Max(1, r.Frames)), 2);
            row["predictor_ms_per_frame"] = Math.Round(runs.Average(r => r.PredictorMs / Math.Max(1, r.Frames)), 2);
            row["decoder_ms_per_second"] = Math.Round(runs.Average(r => r.DecoderMs / Math.Max(1e-9, r.AudioSeconds)), 1);
            row["chunks"] = s0.Chunks;
            row["chunk_times_ms"] = chunkTimes.Select(t => Math.Round(t, 1)).ToArray();
            row["realtime_capable"] = s0.Rtf < 1.0;
            if (s0.HitMaxFrames) Fail($"{tag}/{c.Id}: generation did not stop (max frames)");
            Log($"   {c.Id,-9} stream: first audio {row["first_audio_ms"]} ms, {s0.Frames} frames ({s0.AudioSeconds:F2}s), RTF {row["rtf"]}, " +
                $"talker {row["talker_ms_per_frame"]} ms/f, predictor {row["predictor_ms_per_frame"]} ms/f, decoder {row["decoder_ms_per_second"]} ms/s, " +
                $"stream-vs-full diff {row["stream_vs_full_max_abs_diff"]:G3}");
            _rows.Add(row);
        }
    }

    private async Task SwitchTest(Qwen3TtsEngine engine, List<(ExecutionBackend, string[])> matrix)
    {
        Log("== runtime switching test");
        var order = matrix.Select(m => (m.Item1, m.Item2[0])).ToList();
        order.Add(order[0]);
        var result = new List<object>();
        foreach (var (b, p) in order)
        {
            try
            {
                var sw = Stopwatch.StartNew();
                engine.SwitchBackend(b, p);
                var load = sw.ElapsedMilliseconds;
                var (audio, st) = await engine.SynthesizeAsync(new TtsRequest { Text = "Переключение бэкенда прошло успешно.", Language = "russian", Speaker = "ryan", Sampling = new SamplingOptions { Seed = 7 } });
                Log($"   -> {b}/{p}: switch {load} ms, synth {st.TotalMs:F0} ms, first audio {st.FirstAudioMs:F0} ms, {st.AudioSeconds:F2}s audio");
                result.Add(new { backend = b.ToString(), precision = p, switch_ms = load, first_audio_ms = st.FirstAudioMs, audio_s = st.AudioSeconds, ok = audio.Length > 0 });
                WavFile.Write(Path.Combine(_outDir, "switch", $"{result.Count:D2}_{b}_{p}.wav"), audio, 24000);
            }
            catch (Exception ex) { Fail($"switch to {b}/{p}: {ex.Message}"); }
        }
        _switch = result;
    }

    private List<object> _switch = [];

    private void WriteReports()
    {
        var json = new
        {
            date = DateTime.Now.ToString("s", CultureInfo.InvariantCulture),
            onnxruntime = Microsoft.ML.OnnxRuntime.OrtEnv.Instance().GetVersionString(),
            machine = new { cpu = Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER"), cores = Environment.ProcessorCount, os = Environment.OSVersion.VersionString },
            streaming = options.Streaming,
            failures = _failures,
            runs = _rows,
            switching = _switch,
        };
        File.WriteAllText(Path.Combine(_outDir, "report.json"), JsonSerializer.Serialize(json, new JsonSerializerOptions { WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping }));

        var md = new StringBuilder();
        md.AppendLine($"# Qwen3-TTS 12Hz 0.6B CustomVoice — ONNX Runtime {json.onnxruntime} test report");
        md.AppendLine();
        md.AppendLine($"Date: {json.date}. Streaming: first chunk {options.Streaming.FirstChunkFrames} frames, chunk {options.Streaming.ChunkFrames}..{options.Streaming.MaxChunkFrames} frames, exact streaming codec (KV-cached transformer + 8-frame conv context; 1 frame = 80 ms).");
        md.AppendLine();
        md.AppendLine("| config | case | greedy parity vs PyTorch | first audio, ms | audio, s | RTF | talker ms/frame | predictor ms/frame | decoder ms per audio s | stream = full decode |");
        md.AppendLine("|---|---|---|---:|---:|---:|---:|---:|---:|---|");
        foreach (var r in _rows)
        {
            string parity = r.TryGetValue("greedy_exact", out var ex) && ex is bool b
                ? (b ? "exact" : $"{(double)r["greedy_token_match"]!:P1} (diverges @ frame {r["greedy_first_diff_frame"]})") : "—";
            md.AppendLine($"| {r["config"]} | {r["case"]} | {parity} | {r["first_audio_ms"]} | {r["audio_s"]} | {r["rtf"]} | {r["talker_ms_per_frame"]} | {r["predictor_ms_per_frame"]} | {r["decoder_ms_per_second"]} | {((double)r["stream_vs_full_max_abs_diff"]!):G2} |");
        }
        md.AppendLine();
        md.AppendLine("## Runtime switching (one process)");
        foreach (var s in _switch) md.AppendLine($"- {JsonSerializer.Serialize(s)}");
        md.AppendLine();
        md.AppendLine(_failures.Count == 0 ? "**All checks passed.**" : "## Failures\n" + string.Join("\n", _failures.Select(f => "- " + f)));
        File.WriteAllText(Path.Combine(_outDir, "report.md"), md.ToString());
    }

    internal static List<(ExecutionBackend, string[])> ParseMatrix(string s) =>
        s.Split(';', StringSplitOptions.RemoveEmptyEntries).Select(part =>
        {
            var kv = part.Split(':');
            var b = kv[0].Trim().ToLowerInvariant() switch { "cpu" => ExecutionBackend.Cpu, "cuda" => ExecutionBackend.Cuda, "webgpu" => ExecutionBackend.WebGpu, var x => throw new ArgumentException(x) };
            return (b, kv[1].Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries));
        }).ToList();

    private void Fail(string msg) { _failures.Add(msg); Log("   FAIL " + msg); }

    private void Log(string msg)
    {
        Console.WriteLine(msg);
        File.AppendAllText(Path.Combine(_outDir, "log.txt"), msg + Environment.NewLine);
    }
}
