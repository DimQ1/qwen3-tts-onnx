using System.IO.MemoryMappedFiles;
using System.Numerics.Tensors;

namespace Qwen3Tts.Onnx;

/// <summary>
/// Host-side embedding tables (fp16 on disk). The text table is pre-projected through the talker's
/// text_projection MLP at export time and memory-mapped (151936 x H), so a text token costs one row read.
/// </summary>
public sealed unsafe class EmbeddingTables : IDisposable
{
    private readonly MemoryMappedFile _textFile;
    private readonly MemoryMappedViewAccessor _textView;
    private readonly Half* _text;
    private readonly float[] _codec;       // [3072, H]
    private readonly float[] _cpCodec;     // [G-1, 2048, H]
    private readonly int _cpVocab;

    public int Hidden { get; }

    public EmbeddingTables(ModelConfig cfg)
    {
        Hidden = cfg.HiddenSize;
        _cpVocab = cfg.CodePredictor.VocabSize;
        var textPath = Path.Combine(cfg.Directory, "text_embed_proj.f16.bin");
        _textFile = MemoryMappedFile.CreateFromFile(textPath, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        _textView = _textFile.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
        byte* p = null;
        _textView.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
        _text = (Half*)(p + _textView.PointerOffset);
        _codec = LoadHalf(Path.Combine(cfg.Directory, "codec_embed.f16.bin"));
        _cpCodec = LoadHalf(Path.Combine(cfg.Directory, "cp_codec_embed.f16.bin"));
    }

    internal static float[] LoadHalf(string path)
    {
        var bytes = File.ReadAllBytes(path);
        var halves = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Half>(bytes);
        var r = new float[halves.Length];
        TensorPrimitives.ConvertToSingle(halves, r);
        return r;
    }

    /// <summary>dst += projected text embedding of token (or dst = when add=false).</summary>
    public void Text(int token, Span<float> dst, bool add = false)
    {
        var row = new ReadOnlySpan<Half>(_text + (long)token * Hidden, Hidden);
        if (!add) { TensorPrimitives.ConvertToSingle(row, dst); return; }
        Span<float> tmp = stackalloc float[Hidden];
        TensorPrimitives.ConvertToSingle(row, tmp);
        TensorPrimitives.Add(dst, tmp, dst);
    }

    public ReadOnlySpan<float> Codec(int token) => _codec.AsSpan(token * Hidden, Hidden);

    /// <summary>Embedding of codebook <paramref name="group"/> (1..15) used by the code predictor and the talker input sum.</summary>
    public ReadOnlySpan<float> CpCodec(int group, int token) => _cpCodec.AsSpan(((group - 1) * _cpVocab + token) * Hidden, Hidden);

    public void Dispose()
    {
        _textView.SafeMemoryMappedViewHandle.ReleasePointer();
        _textView.Dispose();
        _textFile.Dispose();
    }
}
