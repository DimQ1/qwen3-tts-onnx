using Microsoft.ML.OnnxRuntime;

namespace Qwen3Tts.Onnx.Native;

/// <summary>Parity of the native LM against ONNX Runtime, and its speed.</summary>
public static class NativeDiagnostics
{
    /// <summary>
    /// Runs the same inputs through the native q8 model and an ONNX fp32 model whose weights were rounded the same way
    /// (tools/export/fakequant_eval.py --block 32 --heads): logits must agree to float rounding.
    /// </summary>
    public static IEnumerable<string> Compare(string onnxDir, string nativeDir, BackendOptions o, int threads, int steps = 6)
    {
        var cfg = ModelConfig.Load(onnxDir);
        int h = cfg.HiddenSize, G = cfg.NumCodeGroups;
        using var pool = new WorkerPool(threads);
        var rnd = new Random(1);
        foreach (var (name, shape, file) in new[] { ("talker", cfg.Talker, "talker"), ("code_predictor", cfg.CodePredictor, "code_predictor") })
        {
            if (!File.Exists(Path.Combine(onnxDir, file + ".onnx"))) { yield return $"{name}: no {file}.onnx in {onnxDir}, skipped"; continue; }
            using var so = OrtBackends.Create(ExecutionBackend.Cpu, o, threads: threads);
            using var ort = new LmRunner(Path.Combine(onnxDir, file + ".onnx"), so, shape, h);
            using var nat = new NativeLm(Path.Combine(nativeDir, file + ".q8.bin"), pool);
            ort.Reserve(64); nat.Reserve(64);
            float[]? heads = null;
            if (ort.HasHeadWeightInput)
            {
                var bytes = File.ReadAllBytes(Path.Combine(onnxDir, "cp_lm_heads.f32.bin"));
                heads = new float[bytes.Length / 4];
                Buffer.BlockCopy(bytes, 0, heads, 0, bytes.Length);
            }
            int per = h * shape.VocabSize;
            int prompt = name == "talker" ? 12 : 2;
            for (int s = 0; s < steps; s++)
            {
                int seq = s == 0 ? prompt : 1;
                var x = new float[seq * h];
                for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() - 0.5) * 0.5f;
                int head = s % (G - 1);
                if (heads is not null)
                {
                    using var hw = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, heads.AsMemory(head * per, per), [h, shape.VocabSize]);
                    ort.Run(x, seq, head, hw);
                }
                else ort.Run(x, seq);
                nat.Run(x, seq, heads is null ? -1 : head);
                var la = ort.Logits; var lb = nat.Logits;
                double max = 0, refMax = 0; int amA = 0, amB = 0;
                for (int i = 0; i < la.Length; i++)
                {
                    max = Math.Max(max, Math.Abs(la[i] - lb[i])); refMax = Math.Max(refMax, Math.Abs(la[i]));
                    if (la[i] > la[amA]) amA = i;
                    if (lb[i] > lb[amB]) amB = i;
                }
                double hd = 0;
                if (!ort.Hidden.IsEmpty) for (int i = 0; i < h; i++) hd = Math.Max(hd, Math.Abs(ort.Hidden[i] - nat.Hidden[i]));
                yield return $"{name} step {s} (seq {seq}, len {nat.Length}): max|dlogit| {max:G3} (max|logit| {refMax:G3}), " +
                             $"argmax {amA} vs {amB}" + (ort.Hidden.IsEmpty ? "" : $", max|dhidden| {hd:G3}");
            }
        }
    }

    /// <summary>One random quad-layout matrix: the int8-activation kernel against the fp32 path (same levels).</summary>
    public static IEnumerable<string> QuadCheck(int bits = 6, int k = 1024, int n = 256, int block = 32)
    {
        int wb = bits switch { 6 => 768, 5 => 640, _ => 512 }, tile = wb + 64 * (32 / block);
        var ms = new MemoryStream();
        var bw = new BinaryWriter(ms);
        bw.Write(k); bw.Write(n); bw.Write(block | bits << 8 | 1 << 17);
        var bytes = new byte[(long)(k / 32) * (n / 32) * tile];
        var rnd = new Random(3);
        rnd.NextBytes(bytes);
        for (long t = 0; t < bytes.Length; t += tile)
        {
            if (bits == 4)                                                   // nibbles must stay <= 14
                for (int c = 0; c < 512; c++) bytes[t + c] = (byte)(rnd.Next(15) | rnd.Next(15) << 4);
            for (int c = wb; c < tile; c += 2) { bytes[t + c] = (byte)rnd.Next(256); bytes[t + c + 1] = 0x24; }   // scales ~0.02
        }
        bw.Write(bytes); ms.Position = 0;
        using var m = new Q8Matrix(new BinaryReader(ms));
        using var pool = new WorkerPool(1);
        var x = new float[k]; var y8 = new float[n]; var yf = new float[n];
        foreach (var dist in new[] { "uniform", "gauss+outliers" })
        {
            for (int i = 0; i < k; i++)
            {
                double u1 = 1 - rnd.NextDouble(), u2 = rnd.NextDouble();
                x[i] = dist == "uniform" ? (float)(rnd.NextDouble() - 0.5) : (float)(Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2));
                if (dist != "uniform" && i % 97 == 0) x[i] *= 30;
            }
            unsafe
            {
                fixed (float* xp = x, a = y8, b = yf)
                {
                    Q8Matrix.Act8 = true; m.Gemv(xp, a, pool);
                    Q8Matrix.Act8 = false; m.Gemv(xp, b, pool);
                    Q8Matrix.Act8 = true;
                }
            }
            double num = 0, den = 0, mx = 0;
            for (int i = 0; i < n; i++) { num += (y8[i] - yf[i]) * (y8[i] - yf[i]); den += yf[i] * yf[i]; mx = Math.Max(mx, Math.Abs(y8[i] - yf[i])); }
            yield return $"{bits}-bit quads {k}x{n} block {block}, x {dist}: relative rms error {Math.Sqrt(num / den):E2}, max abs {mx:G3}";
        }
    }

    /// <summary>
    /// Interleaved kernel A/B (thermal drift hits every variant alike): a predictor-like chain (20 matrices of the
    /// predictor's shapes, from memory) and an L3-resident set (compute only), for each weight format.
    /// </summary>
    public static IEnumerable<string> KernelAb(int threads, int rounds = 5)
    {
        using var pool = new WorkerPool(threads);
        Q8Matrix Make(int k, int n, int bits, int layout)
        {
            int wb = bits switch { 8 => 1024, 6 => 768, 5 => 640, _ => 512 }, tile = wb + 64;
            var ms = new MemoryStream();
            var w = new BinaryWriter(ms);
            w.Write(k); w.Write(n); w.Write(32 | (bits == 8 ? 0 : bits << 8) | layout);
            var bytes = new byte[(long)(k / 32) * (n / 32) * tile];
            new Random(1).NextBytes(bytes);
            for (long t = 0; t < bytes.Length; t += tile)
                for (int c = wb; c < tile; c += 2) { bytes[t + c] = 0x00; bytes[t + c + 1] = 0x3C; }
            w.Write(bytes); ms.Position = 0;
            return new Q8Matrix(new BinaryReader(ms));
        }
        (int K, int N)[] shapes = [(1024, 4096), (2048, 1024), (1024, 6144), (3072, 1024)];
        var variants = new (string Name, int Bits, int Layout, bool Act8)[]
        {
            ("8-bit pairs (int16 act)", 8, 1 << 16, true),
            ("6-bit pairs (int16 act)", 6, 1 << 16, true),
            ("6-bit quads (int8 act)", 6, 1 << 17, true),
            ("6-bit quads (fp32 path)", 6, 1 << 17, false),
            ("5-bit quads (int8 act)", 5, 1 << 17, true),
            ("4-bit quads (int8 act)", 4, 1 << 17, true),
        };
        var chains = variants.Select(v => Enumerable.Range(0, 5).SelectMany(_ => shapes.Select(s => Make(s.K, s.N, v.Bits, v.Layout))).ToArray()).ToArray();
        var l3 = variants.Select(v => new[] { Make(1024, 512, v.Bits, v.Layout), Make(1024, 512, v.Bits, v.Layout) }).ToArray();
        var x = new float[8192]; var y = new float[1 << 16];
        for (int i = 0; i < x.Length; i++) x[i] = (i % 13 - 6) * 0.01f;
        var tc = new double[variants.Length]; var tl = new double[variants.Length];
        for (int r = 0; r < rounds; r++)
            for (int v = 0; v < variants.Length; v++)
            {
                Q8Matrix.Act8 = variants[v].Act8;
                tc[v] += TimeGemv(chains[v], x, y, pool, 15);
                tl[v] += TimeGemv(l3[v], x, y, pool, 400);
            }
        Q8Matrix.Act8 = true;
        for (int v = 0; v < variants.Length; v++)
        {
            long bc = chains[v].Sum(m => m.Bytes), bl = l3[v].Sum(m => m.Bytes);
            yield return $"{variants[v].Name,-26} {threads} thr: predictor-like layer set {bc / 1e6,5:F0} MB {tc[v] / rounds * 1000,6:F2} ms ({bc / (tc[v] / rounds) / 1e9,4:F1} GB/s) | L3 {bl / 1e6:F1} MB {tl[v] / rounds * 1e6,6:F1} µs ({bl / (tl[v] / rounds) / 1e9,4:F1} GB/s)";
        }
        foreach (var c in chains) foreach (var m in c) m.Dispose();
        foreach (var c in l3) foreach (var m in c) m.Dispose();
    }

    /// <summary>Raw GEMV bandwidth: one big matrix (one parallel region per call) vs a chain of layer-sized ones.</summary>
    public static IEnumerable<string> Kernel(int threads, int block = 32, long volume = 2_000_000_000L, int bits = 8)
    {
        long Volume = volume;
        using var pool = new WorkerPool(threads);
        Q8Matrix Make(int k, int n)
        {
            int wb = bits == 6 ? 768 : 1024, tile = wb + 64 * (32 / block);
            var ms = new MemoryStream();
            var w = new BinaryWriter(ms);
            w.Write(k); w.Write(n); w.Write(bits == 6 ? block | 6 << 8 : block);
            var bytes = new byte[(long)(k / 32) * (n / 32) * tile];
            new Random(1).NextBytes(bytes);
            for (long t = 0; t < bytes.Length; t += tile)              // scales: fp16 1.0 (0x3C00), positive normal
                for (int c = wb; c < tile; c += 2) { bytes[t + c] = 0x00; bytes[t + c + 1] = 0x3C; }
            w.Write(bytes); ms.Position = 0;
            return new Q8Matrix(new BinaryReader(ms));
        }
        var x = new float[8192]; var y = new float[1 << 16];
        for (int i = 0; i < x.Length; i++) x[i] = i % 13 * 0.01f;
        var cases = new List<(string, Q8Matrix[])>
        {
            ("one 4096x32768", [Make(4096, 32768)]),
            ("chain 40 x (1024x4096)", Enumerable.Range(0, 40).Select(_ => Make(1024, 4096)).ToArray()),
            ("chain 40 x (1024x1024)", Enumerable.Range(0, 40).Select(_ => Make(1024, 1024)).ToArray()),
            ("L3-resident 4 x (1024x512)", Enumerable.Range(0, 4).Select(_ => Make(1024, 512)).ToArray()),
        };
        foreach (var (name, mats) in cases)
        {
            long bytes = mats.Sum(m => m.Bytes);
            double s = TimeGemv(mats, x, y, pool, Math.Max(3, (int)(Volume / bytes)));
            yield return $"{name}, {threads} threads: {bytes / 1e6:F0} MB, {s * 1000:F2} ms, {bytes / s / 1e9:F1} GB/s";
            foreach (var m in mats) m.Dispose();
        }
    }

    private static unsafe double TimeGemv(Q8Matrix[] mats, float[] x, float[] y, WorkerPool pool, int reps)
    {
        fixed (float* xp = x, yp = y)
        {
            for (int r = 0; r < 2; r++) foreach (var m in mats) m.Gemv(xp, yp, pool);
            var sw = System.Diagnostics.Stopwatch.StartNew();
            for (int r = 0; r < reps; r++) foreach (var m in mats) m.Gemv(xp, yp, pool);
            return sw.Elapsed.TotalSeconds / reps;
        }
    }

    /// <summary>Native LM time since the last call (Q3_PROF=1 in the CLI): matmul / attention / head / rest of Run, total ms.</summary>
    public static string TakeProfile()
    {
        double ms(long v) => v * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        var p = NativeLm.Prof;
        var s = $"native LM: Run {ms(p[3]):F0} ms = matmul {ms(p[0]):F0}, attention {ms(p[1]):F0}, head {ms(p[2]):F0}, other {ms(p[3] - p[0] - p[1] - p[2]):F0}";
        Array.Clear(p);
        return s;
    }

    /// <summary>ms per talker step (at a realistic cache length) and per code-predictor frame (2 + 14 tokens).</summary>
    public static IEnumerable<string> Bench(string nativeDir, int threads, int frames = 40)
    {
        var cfg = ModelConfig.Load(nativeDir);
        int h = cfg.HiddenSize, G = cfg.NumCodeGroups;
        using var pool = new WorkerPool(threads);
        using var talker = new NativeLm(Path.Combine(nativeDir, "talker.q8.bin"), pool);
        using var cp = new NativeLm(Path.Combine(nativeDir, "code_predictor.q8.bin"), pool);
        var x = new float[64 * h];
        var rnd = new Random(2);
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() - 0.5) * 0.5f;
        talker.Reserve(512); cp.Reserve(G + 1);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        talker.Run(x, 64);
        yield return $"talker prefill 64 tokens (first call): {sw.Elapsed.TotalMilliseconds:F1} ms";
        for (int i = 0; i < 2; i++)
        {
            talker.Reset();
            Array.Clear(NativeLm.Prof);
            sw.Restart();
            talker.Run(x, 64);
            yield return $"talker prefill 64 tokens: {sw.Elapsed.TotalMilliseconds:F1} ms | {Split(1)}";
        }
        for (int i = 0; i < 100; i++) talker.Run(x.AsSpan(0, h), 1);   // warm, cache length ~164
        Array.Clear(NativeLm.Prof);
        sw.Restart();
        for (int i = 0; i < frames; i++) talker.Run(x.AsSpan(i * 16 % 60 * h, h), 1);
        double tms = sw.Elapsed.TotalMilliseconds / frames;
        yield return $"talker step: {tms:F2} ms ({talker.StepBytes / tms / 1e6:F1} GB/s weights) | {Split(frames)}";
        for (int f = 0; f < 3; f++) Frame();
        Array.Clear(NativeLm.Prof);
        sw.Restart();
        for (int f = 0; f < frames; f++) Frame();
        double cms = sw.Elapsed.TotalMilliseconds / frames;
        yield return $"code predictor frame: {cms:F2} ms ({cp.StepBytes * (G - 1) / cms / 1e6:F1} GB/s weights) | {Split(frames)}";
        yield return $"frame total: {tms + cms:F1} ms of an 80 ms budget ({threads} threads)";

        static string Split(int n)
        {
            double ms(long v) => v * 1000.0 / System.Diagnostics.Stopwatch.Frequency / n;
            var p = NativeLm.Prof;
            return $"matmul {ms(p[0]):F2}, attention {ms(p[1]):F2}, head {ms(p[2]):F2}, other {ms(p[3] - p[0] - p[1] - p[2]):F2} ms";
        }

        void Frame()
        {
            cp.Reset();
            cp.Run(x.AsSpan(0, 2 * h), 2, 0);
            for (int j = 1; j < G - 1; j++) cp.Run(x.AsSpan(j * h, h), 1, j);
        }
    }
}
