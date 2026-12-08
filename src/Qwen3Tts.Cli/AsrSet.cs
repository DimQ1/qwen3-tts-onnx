using System.Globalization;
using Qwen3Tts.Onnx;
using Qwen3Tts.Onnx.Audio;

namespace Qwen3Tts.Cli;

/// <summary>
/// Builds an ASR evaluation set: every configuration of the matrix speaks the same RU/EN sentences with several
/// sampling seeds. Output is &lt;out&gt;/&lt;config&gt;/&lt;ru|en&gt;/&lt;id&gt;_s&lt;seed&gt;.wav (16 kHz mono PCM16) plus the reference
/// text in a sibling .txt, the layout of nemotron-speech-csharp's tools/WerEval (language comes from the folder).
/// </summary>
internal sealed class AsrSet(EngineOptions options, CliArgs cli, string root)
{
    private static readonly (string Lang, string Id, string Text)[] Sentences =
    [
        ("en", "e1", "Hello! This is a streaming speech synthesis test running on ONNX Runtime."),
        ("en", "e2", "The quick brown fox jumps over the lazy dog, and nobody seems to notice."),
        ("en", "e3", "Could you tell me how to get to the railway station from here?"),
        ("en", "e4", "We finally reached the top of the mountain just before the sun went down."),
        ("en", "e5", "Please remember to close the window before you leave the office tonight."),
        ("ru", "r1", "Привет! Это тест потокового синтеза речи на ONNX Runtime."),
        ("ru", "r2", "Съешь же ещё этих мягких французских булок, да выпей чаю."),
        ("ru", "r3", "Скажите, пожалуйста, как пройти к железнодорожному вокзалу?"),
        ("ru", "r4", "Мы добрались до вершины горы как раз перед самым закатом."),
        ("ru", "r5", "Не забудьте закрыть окно, когда будете уходить из офиса вечером."),
    ];

    /// <summary>--quick: 3 EN + 3 RU sentences (one question each) for the under-5-minute quality gate.</summary>
    private static readonly string[] Quick = ["e2", "e3", "e5", "r2", "r3", "r5"];

    public async Task RunAsync()
    {
        var sentences = cli.Has("quick") ? Sentences.Where(x => Quick.Contains(x.Id)).ToArray() : Sentences;
        var outDir = cli.Get("out") ?? Path.Combine(root, "results", "asr-" + DateTime.Now.ToString("yyyyMMdd-HHmmss", CultureInfo.InvariantCulture));
        var matrix = TestSuite.ParseMatrix(cli.Get("matrix") ?? "cpu:fp32,int8");
        int seeds = int.Parse(cli.Get("seeds") ?? (cli.Has("quick") ? "2" : "3"));
        int maxFrames = int.Parse(cli.Get("max-frames") ?? "300");
        var speaker = cli.Get("speaker") ?? "ryan";
        Console.WriteLine($"ASR set -> {outDir}");

        Qwen3TtsEngine? engine = null;
        try
        {
            foreach (var (backend, precisions) in matrix)
                foreach (var precision in precisions)
                {
                    if (engine is null) engine = Qwen3TtsEngine.Create(options, backend, precision);
                    else engine.SwitchBackend(backend, precision);
                    // a precision given as a path is tagged by its folder name
                    var tag = $"{backend.ToString().ToLowerInvariant()}-{Path.GetFileName(precision.TrimEnd('\\', '/'))}{cli.Get("tag")}";
                    Console.WriteLine($"== {tag}: {engine.Precision}");
                    int overruns = 0;
                    double audio = 0, wall = 0, first = 0, talker = 0, predictor = 0;
                    await engine.SynthesizeAsync(new TtsRequest { Text = "Warm up.", Language = "english", Speaker = speaker, MaxFrames = 20 });
                    foreach (var (lang, id, text) in sentences)
                        for (int s = 0; s < seeds; s++)
                        {
                            // the streaming path, as an application plays it
                            var st = new SynthesisStats();
                            var chunks = new List<float[]>();
                            await foreach (var ch in engine.StreamAsync(new TtsRequest
                            {
                                Text = text, Language = lang == "ru" ? "russian" : "english", Speaker = speaker, MaxFrames = maxFrames,
                                Instruct = cli.Get("instruct"),
                                Sampling = new SamplingOptions
                                {
                                    Seed = int.Parse(cli.Get("seed-base") ?? "1000") + s,
                                    Temperature = cli.Get("temperature") is { } tv ? float.Parse(tv, System.Globalization.CultureInfo.InvariantCulture) : 0.9f,
                                    SubtalkerTemperature = cli.Get("sub-temperature") is { } sv ? float.Parse(sv, System.Globalization.CultureInfo.InvariantCulture) : 0.9f,
                                },
                            }, st))
                                chunks.Add(ch.Samples);
                            var pcm = chunks.SelectMany(c => c).ToArray();
                            if (st.Frames >= maxFrames) overruns++;
                            audio += st.AudioSeconds; wall += st.TotalMs / 1000; first += st.FirstAudioMs;
                            talker += st.TalkerMs; predictor += st.PredictorMs;
                            var path = Path.Combine(outDir, tag, lang, $"{id}_s{s}");
                            WavFile.Write(path + ".wav", Resample(pcm, engine.Config.SampleRate, 16000), 16000);
                            File.WriteAllText(path + ".txt", text);
                        }
                    int n = sentences.Length * seeds;
                    double frames = audio * engine.Config.SampleRate / engine.Config.SamplesPerFrame;
                    Console.WriteLine($"   {n} utterances, {audio:F0} s audio, stream RTF {wall / audio:F3}, first audio {first / n:F0} ms, " +
                                      $"talker {talker / frames:F1} ms/f, predictor {predictor / frames:F1} ms/f, runaway (>= {maxFrames} frames): {overruns}");
                    Directory.CreateDirectory(outDir);
                    File.AppendAllText(Path.Combine(outDir, "speed.tsv"),
                        string.Join('\t', tag, $"{wall / audio:F4}", $"{first / n:F0}", $"{talker / frames:F2}", $"{predictor / frames:F2}", overruns) + Environment.NewLine);
                }
        }
        finally { engine?.Dispose(); }
    }

    /// <summary>Windowed-sinc (Blackman, 32 taps per side) band-limited resampler.</summary>
    internal static float[] Resample(ReadOnlySpan<float> x, int from, int to)
    {
        if (from == to) return x.ToArray();
        double ratio = (double)to / from, cutoff = 0.95 * Math.Min(1.0, ratio);
        const int half = 32;
        int n = (int)Math.Floor(x.Length * ratio);
        var y = new float[n];
        double step = 1.0 / ratio;
        for (int i = 0; i < n; i++)
        {
            double t = i * step;
            int c = (int)Math.Floor(t);
            double acc = 0;
            for (int k = c - half + 1; k <= c + half; k++)
            {
                if ((uint)k >= (uint)x.Length) continue;
                double d = (t - k) * cutoff;
                double sinc = Math.Abs(d) < 1e-9 ? 1 : Math.Sin(Math.PI * d) / (Math.PI * d);
                double w = (t - k) / half;
                double win = Math.Abs(w) >= 1 ? 0 : 0.42 + 0.5 * Math.Cos(Math.PI * w) + 0.08 * Math.Cos(2 * Math.PI * w);
                acc += x[k] * sinc * win;
            }
            y[i] = (float)(acc * cutoff);
        }
        return y;
    }
}
