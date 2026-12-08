namespace Qwen3Tts.Onnx;

public sealed record SamplingOptions
{
    public bool DoSample { get; init; } = true;
    public int TopK { get; init; } = 50;
    public float TopP { get; init; } = 1.0f;
    public float Temperature { get; init; } = 0.9f;
    public float RepetitionPenalty { get; init; } = 1.05f;
    public bool SubtalkerDoSample { get; init; } = true;
    public int SubtalkerTopK { get; init; } = 50;
    public float SubtalkerTopP { get; init; } = 1.0f;
    public float SubtalkerTemperature { get; init; } = 0.9f;
    public int? Seed { get; init; }

    /// <summary>Deterministic argmax decoding (used for parity tests against the PyTorch reference).</summary>
    public static SamplingOptions Greedy { get; } = new() { DoSample = false, SubtalkerDoSample = false };
}

/// <summary>Logits processing identical to the HF generate() pipeline used by qwen-tts:
/// repetition penalty -> suppress_tokens -> min_new_tokens -> temperature -> top-k -> top-p -> multinomial.</summary>
internal sealed class Sampler(SamplingOptions o)
{
    private readonly Random _rng = o.Seed is { } s ? new Random(s) : new Random();
    private float[] _buf = [];
    private int[] _idx = [];
    private float[] _keys = [];

    public int SampleTalker(ReadOnlySpan<float> logits, IReadOnlySet<int> history, int generated, int eos, int minNewTokens = 2)
    {
        var x = Scratch(logits);
        if (o.RepetitionPenalty != 1f)
            foreach (var t in history)
                x[t] = x[t] < 0 ? x[t] * o.RepetitionPenalty : x[t] / o.RepetitionPenalty;
        // the last 1024 ids of the codec vocab are control tokens: only EOS may be generated
        for (int i = x.Length - 1024; i < x.Length; i++)
            if (i != eos) x[i] = float.NegativeInfinity;
        if (generated < minNewTokens) x[eos] = float.NegativeInfinity;
        return o.DoSample ? Sample(x, o.Temperature, o.TopK, o.TopP) : ArgMax(x);
    }

    public int SampleSubtalker(ReadOnlySpan<float> logits)
    {
        var x = Scratch(logits);
        return o.SubtalkerDoSample ? Sample(x, o.SubtalkerTemperature, o.SubtalkerTopK, o.SubtalkerTopP) : ArgMax(x);
    }

    /// <summary>cp_frame.onnx samples temperature -> top-k(<paramref name="graphTopK"/>) -> multinomial; top-p is not in the graph.</summary>
    public bool SubtalkerFitsFrameGraph(int graphTopK) =>
        !o.SubtalkerDoSample || o.SubtalkerTemperature <= 0 || (o.SubtalkerTopK == graphTopK && o.SubtalkerTopP >= 1f);

    public float SubtalkerInverseTemperature => o.SubtalkerDoSample && o.SubtalkerTemperature > 0 ? 1f / o.SubtalkerTemperature : 1f;

    /// <summary>Uniforms for the in-graph sampler; zeros pick the top-1 code (greedy).</summary>
    public void SubtalkerUniforms(Span<float> r)
    {
        if (!o.SubtalkerDoSample || o.SubtalkerTemperature <= 0) { r.Clear(); return; }
        for (int i = 0; i < r.Length; i++) r[i] = (float)_rng.NextDouble();
    }

    private Span<float> Scratch(ReadOnlySpan<float> logits)
    {
        if (_buf.Length < logits.Length) { _buf = new float[logits.Length]; _idx = new int[logits.Length]; }
        var x = _buf.AsSpan(0, logits.Length);
        logits.CopyTo(x);
        return x;
    }

    private static int ArgMax(ReadOnlySpan<float> x)
    {
        int best = 0;
        for (int i = 1; i < x.Length; i++) if (x[i] > x[best]) best = i;
        return best;
    }

    private int Sample(Span<float> x, float temperature, int topK, float topP)
    {
        if (temperature <= 0) return ArgMax(x);
        int n = x.Length;
        var idx = _idx.AsSpan(0, n);
        for (int i = 0; i < n; i++) { idx[i] = i; x[i] /= temperature; }
        int k = topK > 0 ? Math.Min(topK, n) : n;
        // partial selection of the k largest logits (k is small: 50)
        if (_keys.Length < n) _keys = new float[n];
        var keys = _keys;
        for (int i = 0; i < n; i++) keys[i] = -x[i];          // ascending sort of negated logits = descending logits
        Array.Sort(keys, _idx, 0, n);
        for (int i = 0; i < k; i++) keys[i] = -keys[i];
        float max = keys[0];
        Span<double> p = stackalloc double[k];
        double sum = 0;
        for (int i = 0; i < k; i++) { p[i] = float.IsNegativeInfinity(keys[i]) ? 0 : Math.Exp(keys[i] - max); sum += p[i]; }
        int keep = k;
        if (topP < 1f)
        {
            double cum = 0;
            for (int i = 0; i < k; i++)
            {
                cum += p[i] / sum;
                if (cum >= topP) { keep = i + 1; break; }
            }
            sum = 0;
            for (int i = 0; i < keep; i++) sum += p[i];
        }
        double r = _rng.NextDouble() * sum;
        for (int i = 0; i < keep; i++)
        {
            r -= p[i];
            if (r <= 0) return _idx[i];
        }
        return _idx[keep - 1];
    }
}
