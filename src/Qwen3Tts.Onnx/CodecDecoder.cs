using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Qwen3Tts.Onnx;

/// <summary>
/// Qwen3-TTS-Tokenizer-12Hz decoder: codes [1,16,T] -> PCM [1, T*1920] at 24 kHz.
/// The network is causal, so streaming decodes [left context + new frames] and drops the context samples.
/// </summary>
internal sealed class CodecDecoder : IDisposable
{
    private readonly InferenceSession _session;
    private readonly RunOptions _ro = new();
    public int SamplesPerFrame { get; }
    public int Groups { get; }

    public CodecDecoder(string path, SessionOptions options, int groups, int samplesPerFrame)
    {
        _session = new InferenceSession(path, options);
        Groups = groups;
        SamplesPerFrame = samplesPerFrame;
    }

    /// <summary>Decodes frames [start, end) of <paramref name="frames"/> using up to <paramref name="leftContext"/> preceding frames
    /// as context; returns only the samples of the new frames.</summary>
    public float[] Decode(IReadOnlyList<int[]> frames, int start, int end, int leftContext)
    {
        int ctx = Math.Min(leftContext, start);
        int from = start - ctx, n = end - from;
        var codes = new long[Groups * n];
        for (int t = 0; t < n; t++)
        {
            var f = frames[from + t];
            for (int g = 0; g < Groups; g++) codes[g * n + t] = f[g];
        }
        using var input = OrtValue.CreateTensorValueFromMemory(codes, [1, Groups, n]);
        using var outputs = _session.Run(_ro, ["codes"], [input], ["audio"]);
        var audio = outputs[0].GetTensorDataAsSpan<float>();
        return audio[(ctx * SamplesPerFrame)..].ToArray();
    }

    public void Dispose() { _ro.Dispose(); _session.Dispose(); }
}
