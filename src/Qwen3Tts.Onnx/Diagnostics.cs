namespace Qwen3Tts.Onnx;

/// <summary>Cross-backend numerical check of the decoder graphs: identical inputs, compare logits step by step.</summary>
public static class Diagnostics
{
    public static IEnumerable<string> CompareBackends(string modelDir, ExecutionBackend a, ExecutionBackend b, BackendOptions o, int steps = 6, int capacity = 64, int resetEvery = 0, float amplitude = 0.1f, bool fixedTotalB = false, bool graphB = false)
    {
        var cfg = ModelConfig.Load(modelDir);
        int h = cfg.HiddenSize;
        var rnd = new Random(1);
        foreach (var (name, shape, file) in new[] { ("talker", cfg.Talker, "talker.onnx"), ("code_predictor", cfg.CodePredictor, "code_predictor.onnx") })
        {
            using var soA = OrtBackends.Create(a, o);
            using var soB = OrtBackends.Create(b, o, cudaGraph: graphB);
            using var ra = new LmRunner(Path.Combine(modelDir, file), soA, shape, h, OrtBackends.Device(a, o));
            // Q3_TALKER: another talker graph for side b (e.g. talker_explicit.onnx against talker.onnx)
            var fileB = name == "talker" ? Environment.GetEnvironmentVariable("Q3_TALKER") ?? file : file;
            using var rb = new LmRunner(Path.Combine(modelDir, fileB), soB, shape, h, OrtBackends.Device(b, o), cudaGraph: graphB);
            ra.Reserve(capacity); rb.Reserve(capacity); rb.FixedTotal = fixedTotalB;
            using var headW = ra.HasHeadWeightInput ? RandomHead(h, shape.VocabSize, rnd) : null;
            yield return $"{name}: KV memory {ra.DeviceName} vs {rb.DeviceName}";
            int prompt = name == "talker" ? 12 : 2;
            for (int s = 0; s < steps; s++)
            {
                bool restart = s == 0 || (resetEvery > 0 && s % resetEvery == 0);
                if (restart) { ra.Reset(); rb.Reset(); }
                int seq = restart ? prompt : 1;
                var x = new float[seq * h];
                for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() - 0.5) * amplitude;
                var head = headW;
                ra.Run(x, seq, s % 15, head); rb.Run(x, seq, s % 15, head);
                double max = 0, ref_ = 0;
                var la = ra.Logits; var lb = rb.Logits;
                int amA = 0, amB = 0;
                for (int i = 0; i < la.Length; i++)
                {
                    max = Math.Max(max, Math.Abs(la[i] - lb[i])); ref_ = Math.Max(ref_, Math.Abs(la[i]));
                    if (la[i] > la[amA]) amA = i;
                    if (lb[i] > lb[amB]) amB = i;
                }
                yield return $"{name} step {s} (seq {seq}, len {ra.Length}): max|dlogit| {max:G3} (max|logit| {ref_:G3}), argmax {amA} vs {amB}";
            }
        }
    }

    /// <summary>Talker prompt from a saved prefix + the rest vs the whole prompt (same runner): logits must agree.</summary>
    public static IEnumerable<string> PrefixCheck(string modelDir, ExecutionBackend b, BackendOptions o, bool graph, int rows, int prefix, int maxRows)
    {
        var cfg = ModelConfig.Load(modelDir);
        int h = cfg.HiddenSize;
        using var so = OrtBackends.Create(b, o, cudaGraph: graph);
        using var r = new LmRunner(Path.Combine(modelDir, Environment.GetEnvironmentVariable("Q3_TALKER") ?? "talker.onnx"), so, cfg.Talker, h,
                                   OrtBackends.Device(b, o), graph) { MaxRowsPerRun = maxRows };
        var rnd = new Random(3);
        var x = new float[rows * h];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() - 0.5) * 0.1f;
        // prompt, then 4 decode steps: logits of the last step
        float[] Steps() { for (int i = 0; i < 4; i++) r.Run(x.AsSpan(i * h, h), 1); return r.Logits.ToArray(); }
        float[] Whole() { r.Fit(256); r.Run(x, rows); return Steps(); }
        var a = Whole();
        r.Fit(256); r.Run(x.AsSpan(0, prefix * h), prefix); r.SavePrefix("k");
        r.Run(x.AsSpan(prefix * h), rows - prefix);
        var b1 = Steps();
        for (int rep = 0; rep < 3; rep++)
        {
            r.Fit(256);
            bool hit = r.RestorePrefix("k");
            r.Run(x.AsSpan(prefix * h), rows - prefix);
            var c = Steps();
            yield return $"rep {rep}: hit {hit}, len {r.Length}: whole vs restored max|d| {MaxDiff(a, c):G3}, split vs restored {MaxDiff(b1, c):G3}";
        }
        var a2 = Whole();
        yield return $"whole again vs whole: {MaxDiff(a, a2):G3}; split vs whole {MaxDiff(a, b1):G3}";
        static double MaxDiff(float[] p, float[] q) { double m = 0; for (int i = 0; i < p.Length; i++) m = Math.Max(m, Math.Abs(p[i] - q[i])); return m; }
    }

    internal static Microsoft.ML.OnnxRuntime.OrtValue RandomHead(int h, int vocab, Random rnd)
    {
        var w = new float[h * vocab];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rnd.NextDouble() - 0.5) * 0.2f;
        return Microsoft.ML.OnnxRuntime.OrtValue.CreateTensorValueFromMemory(w, [h, vocab]);
    }
}

/// <summary>Micro-benchmark of one decoder graph (ms per run), the way the engine drives it.</summary>
public static class Bench
{
    public static IEnumerable<string> CodePredictor(string modelDir, ExecutionBackend b, BackendOptions o, bool cudaGraph, int frames = 30)
    {
        var cfg = ModelConfig.Load(modelDir);
        int h = cfg.HiddenSize;
        using var so = OrtBackends.Create(b, o, cudaGraph: cudaGraph);
        using var r = new LmRunner(Path.Combine(modelDir, "code_predictor.onnx"), so, cfg.CodePredictor, h, OrtBackends.Device(b, o), cudaGraph);
        r.Reserve(cfg.NumCodeGroups + 1);
        using var head = r.HasHeadWeightInput ? Diagnostics.RandomHead(h, cfg.CodePredictor.VocabSize, new Random(5)) : null;
        var x2 = new float[2 * h]; var x1 = new float[h];
        new Random(3).NextSingle();
        for (int i = 0; i < x2.Length; i++) x2[i] = (i % 7) * 0.01f;
        for (int i = 0; i < x1.Length; i++) x1[i] = (i % 5) * 0.01f;
        var sw = new System.Diagnostics.Stopwatch();
        for (int f = 0; f < frames + 3; f++)
        {
            if (f == 3) sw.Restart();
            r.Reset();
            r.Run(x2, 2, 0, head);
            for (int j = 1; j < cfg.NumCodeGroups - 1; j++) r.Run(x1, 1, j, head);
        }
        sw.Stop();
        yield return $"code_predictor on {b} (cuda graph {cudaGraph}): {sw.Elapsed.TotalMilliseconds / frames:F2} ms/frame, " +
                     $"{sw.Elapsed.TotalMilliseconds / frames / (cfg.NumCodeGroups - 1):F3} ms/run";
    }

    public static string Talker(string modelDir, ExecutionBackend b, BackendOptions o, int steps = 40, int capacity = 0, bool cudaGraph = false)
    {
        var cfg = ModelConfig.Load(modelDir);
        int h = cfg.HiddenSize;
        using var so = OrtBackends.Create(b, o, cudaGraph: cudaGraph);
        using var r = new LmRunner(Path.Combine(modelDir, Environment.GetEnvironmentVariable("Q3_TALKER") ?? "talker.onnx"), so, cfg.Talker, h,
                                   OrtBackends.Device(b, o), cudaGraph);
        r.Reserve(Math.Max(capacity, 30 + steps + 8));
        var p = new float[30 * h]; var x = new float[h];
        for (int i = 0; i < p.Length; i++) p[i] = (i % 11) * 0.003f;
        for (int i = 0; i < x.Length; i++) x[i] = (i % 5) * 0.01f;
        r.Run(p, 30);
        // one prompt as in BuildPrompt (~10 rows) in one run, and the cost of a run by its row count
        var pw = System.Diagnostics.Stopwatch.StartNew();
        for (int i = 0; i < 5; i++) { r.Reset(); r.Run(p.AsSpan(0, 10 * h), 10); }
        double prefill = pw.Elapsed.TotalMilliseconds / 5;
        var bySeq = new System.Text.StringBuilder();
        foreach (int sq in new[] { 1, 2, 4, 8 })
        {
            for (int i = 0; i < 2; i++) { r.Reset(); r.Run(p.AsSpan(0, sq * h), sq); }
            var qw = System.Diagnostics.Stopwatch.StartNew();
            for (int i = 0; i < 5; i++) { r.Reset(); r.Run(p.AsSpan(0, sq * h), sq); }
            bySeq.Append($" seq{sq} {qw.Elapsed.TotalMilliseconds / 5:F1}");
        }
        r.Reset(); r.Run(p, 30);
        for (int i = 0; i < 5; i++) r.Run(x, 1);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        for (int i = 0; i < steps; i++) r.Run(x, 1);
        return $"talker on {b} (capacity {Math.Max(capacity, 30 + steps + 8)}, cuda graph {cudaGraph}): {sw.Elapsed.TotalMilliseconds / steps:F2} ms/step, prefill(10) {prefill:F1} ms, run ms by rows:{bySeq}";
    }

    /// <summary>
    /// Any static-shape graph on a backend: every input a zero-filled device tensor, every output bound to the device,
    /// optionally captured as a CUDA graph. For kernel-level experiments (tools/export/op_bench.py builds the graphs).
    /// </summary>
    /// <remarks>
    /// LM graphs work too: dynamic sequence dims are 1, other dynamic dims (the KV length) are <paramref name="capacity"/>,
    /// total_sequence_length = capacity, seqlens_k = <paramref name="past"/>, and every present.* output shares its
    /// past_key_values.* buffer, as in the engine.
    /// </remarks>
    public static string Graph(string path, ExecutionBackend b, BackendOptions o, bool cudaGraph, int runs = 200, int capacity = 64, int past = 16)
    {
        using var so = OrtBackends.Create(b, o, cudaGraph: cudaGraph);
        using var s = new Microsoft.ML.OnnxRuntime.InferenceSession(path, so);
        var dev = OrtBackends.Device(b, o);
        using var alloc = dev is null ? null : new Microsoft.ML.OnnxRuntime.OrtAllocator(s, dev.Memory);
        var a = alloc ?? Microsoft.ML.OnnxRuntime.OrtAllocator.DefaultInstance;
        var cpu = Microsoft.ML.OnnxRuntime.OrtAllocator.DefaultInstance;
        using var bind = s.CreateIoBinding();
        var vals = new List<Microsoft.ML.OnnxRuntime.OrtValue>();
        var byName = new Dictionary<string, Microsoft.ML.OnnxRuntime.OrtValue>();
        long[] Shape(string name, Microsoft.ML.OnnxRuntime.NodeMetadata m) => m.Dimensions.Select((d, i) => d > 0 ? d
            : name.StartsWith("past", StringComparison.Ordinal) || name.StartsWith("present", StringComparison.Ordinal)
              || m.SymbolicDimensions[i] is "total_seq" or "past_seq" ? capacity : 1L).ToArray();
        var ints = new Dictionary<string, int>(StringComparer.Ordinal) { ["total_sequence_length"] = capacity, ["seqlens_k"] = past, ["head_index"] = 0, ["position_ids"] = past };
        foreach (var (n, m) in s.InputMetadata)
        {
            Microsoft.ML.OnnxRuntime.OrtValue v;
            if (ints.TryGetValue(n, out int iv))
            {
                // small int inputs are written on the host; total_sequence_length stays a CPU input (GQA reads it there)
                var host = Microsoft.ML.OnnxRuntime.OrtValue.CreateAllocatedTensorValue(cpu, m.ElementDataType, Shape(n, m));
                if (m.ElementDataType == Microsoft.ML.OnnxRuntime.Tensors.TensorElementType.Int64) host.GetTensorMutableDataAsSpan<long>().Fill(iv);
                else host.GetTensorMutableDataAsSpan<int>().Fill(iv);
                v = host;
                if (dev is not null && n != "total_sequence_length")
                {
                    v = Microsoft.ML.OnnxRuntime.OrtValue.CreateAllocatedTensorValue(a, m.ElementDataType, Shape(n, m));
                    dev.Copy.Upload(host, v, host.GetTensorMutableRawData().Length);
                    vals.Add(host);
                }
            }
            else
            {
                v = Microsoft.ML.OnnxRuntime.OrtValue.CreateAllocatedTensorValue(a, m.ElementDataType, Shape(n, m));
                if (dev is not null) dev.Copy.Zero(v); else v.GetTensorMutableRawData().Clear();
            }
            vals.Add(v); byName[n] = v; bind.BindInput(n, v);
        }
        foreach (var (n, m) in s.OutputMetadata)
        {
            if (n.StartsWith("present", StringComparison.Ordinal) && byName.TryGetValue("past_key_values" + n["present".Length..], out var shared))
            { bind.BindOutput(n, shared); continue; }
            var v = Microsoft.ML.OnnxRuntime.OrtValue.CreateAllocatedTensorValue(a, m.ElementDataType, Shape(n, m));
            vals.Add(v); bind.BindOutput(n, v);
        }
        using var ro = new Microsoft.ML.OnnxRuntime.RunOptions();
        if (cudaGraph) ro.AddRunConfigEntry("gpu_graph_id", "1");
        for (int i = 0; i < 5; i++) s.RunWithBinding(ro, bind);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        for (int i = 0; i < runs; i++) s.RunWithBinding(ro, bind);
        double ms = sw.Elapsed.TotalMilliseconds / runs;
        foreach (var v in vals) v.Dispose();
        return $"{Path.GetFileName(path)} on {b} (graph {cudaGraph}, capacity {capacity}): {ms:F3} ms/run";
    }

    /// <summary>The CPU decoder with and without the fused Snake op on the same codes: SNR of the difference.</summary>
    public static string DecoderFusedSnr(string codecDir, BackendOptions o, int frames = 96, int chunk = 8)
    {
        using var so1 = OrtBackends.Create(ExecutionBackend.Cpu, o, threads: 2, spin: false);
        using var so2 = OrtBackends.Create(ExecutionBackend.Cpu, o, threads: 2, spin: false);
        using var a = new StreamingCodecDecoder(codecDir, so1, 16, cpuOps: false);
        using var b = new StreamingCodecDecoder(codecDir, so2, 16, cpuOps: true, winograd: true);
        var rnd = new Random(11);
        var codes = Enumerable.Range(0, frames).Select(_ => Enumerable.Range(0, 16).Select(_ => rnd.Next(2048)).ToArray()).ToList();
        double sig = 0, err = 0, max = 0;
        for (int s = 0; s < frames; s += chunk)
        {
            var x = a.Decode(codes, s, Math.Min(frames, s + chunk)); var y = b.Decode(codes, s, Math.Min(frames, s + chunk));
            for (int i = 0; i < x.Length; i++) { sig += x[i] * (double)x[i]; err += (x[i] - y[i]) * (double)(x[i] - y[i]); max = Math.Max(max, Math.Abs(x[i] - y[i])); }
        }
        return $"fused Snake ({b.FusedSnake}), Winograd ({b.Winograd}) vs ORT ops: SNR {10 * Math.Log10(sig / Math.Max(err, 1e-30)):F1} dB, max |diff| {max:G3}";
    }

    /// <summary>Streaming codec decoder cost: seconds of compute per second of audio.</summary>
    public static string Decoder(string codecDir, ExecutionBackend b, BackendOptions o, int threads, int chunk, int frames = 96)
    {
        using var so = OrtBackends.Create(b, o, threads: threads, spin: false);
        using var d = new StreamingCodecDecoder(codecDir, so, 16, cpuOps: b == ExecutionBackend.Cpu, winograd: true);
        var rnd = new Random(7);
        var codes = Enumerable.Range(0, frames + chunk).Select(_ => Enumerable.Range(0, 16).Select(_ => rnd.Next(2048)).ToArray()).ToList();
        d.Decode(codes, 0, chunk);   // warm-up
        d.Reset();
        var sw = System.Diagnostics.Stopwatch.StartNew();
        for (int s = 0; s < frames; s += chunk) d.Decode(codes, s, Math.Min(frames, s + chunk));
        double audio = frames * d.SamplesPerFrame / 24000.0;
        return $"decoder on {b}{(d.FusedSnake ? " (fused Snake)" : "")}{(d.Winograd ? " (Winograd)" : "")}, {threads} threads, chunk {chunk}: {sw.Elapsed.TotalSeconds / audio:F3} s per audio second";
    }
}

/// <summary>cp_frame.onnx on two backends with the same inputs (greedy and sampled): codes and embedding sums.</summary>
public static class FrameDiagnostics
{
    public static IEnumerable<string> Compare(string modelDir, ExecutionBackend a, ExecutionBackend b, BackendOptions o, int frames = 5, bool captureB = false)
    {
        var cfg = ModelConfig.Load(modelDir);
        int h = cfg.HiddenSize, n = cfg.NumCodeGroups - 1;
        var path = Path.Combine(modelDir, Environment.GetEnvironmentVariable("Q3_FRAME") ?? "cp_frame.onnx");
        using var soA = OrtBackends.Create(a, o); using var soB = OrtBackends.Create(b, o, cudaGraph: captureB);
        using var ra = new CpFrameRunner(path, soA, h, n, OrtBackends.Device(a, o));
        using var rb = new CpFrameRunner(path, soB, h, n, OrtBackends.Device(b, o), captureB);
        var rnd = new Random(7);
        var x = new float[2 * h]; var r = new float[n];
        var ca = new int[n]; var cb = new int[n];
        for (int f = 0; f < frames; f++)
        {
            for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() - 0.5);
            bool greedy = f % 2 == 0;
            for (int i = 0; i < n; i++) r[i] = greedy ? 0 : (float)rnd.NextDouble();
            ra.Run(x, r, 1 / 0.9f, ca); rb.Run(x, r, 1 / 0.9f, cb);
            double d = 0;
            for (int i = 0; i < h; i++) d = Math.Max(d, Math.Abs(ra.EmbedSum[i] - rb.EmbedSum[i]));
            yield return $"frame {f} ({(greedy ? "greedy" : "sampled")}): {a} [{string.Join(',', ca)}]\n          {b} [{string.Join(',', cb)}]  max|dsum| {d:G3}";
        }
    }

    /// <summary>ms per frame of cp_frame.onnx (one Run = 15 code-predictor steps + sampling).</summary>
    public static string Bench(string modelDir, ExecutionBackend b, BackendOptions o, bool capture, int frames = 30)
    {
        var cfg = ModelConfig.Load(modelDir);
        int h = cfg.HiddenSize, n = cfg.NumCodeGroups - 1;
        using var so = OrtBackends.Create(b, o, cudaGraph: capture);
        using var r = new CpFrameRunner(Path.Combine(modelDir, Environment.GetEnvironmentVariable("Q3_FRAME") ?? "cp_frame.onnx"), so, h, n, OrtBackends.Device(b, o), capture);
        var x = new float[2 * h]; var rnd = new float[n]; var c = new int[n];
        var rng = new Random(3);
        var sw = new System.Diagnostics.Stopwatch();
        for (int f = 0; f < frames + 3; f++)
        {
            if (f == 3) sw.Restart();
            for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() - 0.5);
            for (int i = 0; i < n; i++) rnd[i] = (float)rng.NextDouble();
            r.Run(x, rnd, 1 / 0.9f, c);
        }
        return $"cp_frame on {b} (capture {capture}): {sw.Elapsed.TotalMilliseconds / frames:F2} ms/frame";
    }
}
