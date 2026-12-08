namespace Qwen3Tts.Onnx;

/// <summary>What the engine needs from a decoder stack: ONNX Runtime (<see cref="LmRunner"/>) or native (Native.NativeLm).</summary>
internal interface IDecoderLm : IDisposable
{
    void Reserve(long capacity);
    void Reset();
    /// <summary>Appends <paramref name="seq"/> tokens; Logits/Hidden then belong to the last one.</summary>
    void Run(ReadOnlySpan<float> embeds, int seq, int headIndex = -1);
    ReadOnlySpan<float> Logits { get; }
    ReadOnlySpan<float> Hidden { get; }
    int Length { get; }
    long Capacity { get; }
    /// <summary>The cache can grow while keeping its content (<see cref="Grow"/>); otherwise reserve the maximum up front.</summary>
    bool CanGrow { get; }
    /// <summary>Starts a sequence with room for about <paramref name="capacity"/> positions (content discarded).</summary>
    void Fit(long capacity);
    /// <summary>Makes room for <paramref name="capacity"/> positions, keeping the cached ones.</summary>
    void Grow(long capacity);
}
